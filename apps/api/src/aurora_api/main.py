from __future__ import annotations

import asyncio
import platform
import shutil
import subprocess
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from aurora_api.schemas import (
    BinaryInfo,
    CreateProfileResponse,
    EngineInfo,
    GpuInfo,
    RuntimeInfo,
    RuntimePlatformInfo,
    TorchInfo,
    TTSRequest,
    TTSResponse,
    VoiceProfileResponse,
)
from voice_ai.config import AuroraPaths, load_config
from voice_ai.profiles import TrainingMode
from voice_ai.service import VoiceStudioService
from voice_ai.tts.manager import list_engines as list_tts_engines

app = FastAPI(title="Aurora Voice Lab API", version="0.1.0")

_paths = AuroraPaths.default()
_service = VoiceStudioService(_paths)
_config = load_config()


def _build_rate_volume(payload: TTSRequest) -> dict:
    controls = {}
    if payload.rate is not None:
        controls["rate"] = payload.rate
    if payload.volume is not None:
        controls["volume"] = payload.volume
    return controls


def _resolve_ffmpeg_binary() -> str:
    env_binary = os.getenv("AURORA_FFMPEG_BINARY")
    if env_binary:
        return env_binary
    return _config.get("processing", {}).get("ffmpeg_binary", "ffmpeg")


def _evaluate_profile_status(score: float) -> str:
    threshold = float(_config.get("voice_profile", {}).get("quality_threshold", 0))
    return "created" if score >= threshold else "created_low_quality"


def _to_profile_response(profile) -> VoiceProfileResponse:
    return VoiceProfileResponse(**profile.to_json())


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[7:]
        value = value.strip().strip("'").strip('"')
        if not key or key in os.environ:
            continue
        os.environ[key] = value


def _probe_torch_runtime() -> TorchInfo:
    torch_info: dict[str, object] = {"available": False}
    try:
        import importlib.util

        if importlib.util.find_spec("torch") is None:
            torch_info["note"] = "torch module not installed"
            return TorchInfo(**torch_info)

        import torch

        torch_info.update(
            {
                "available": True,
                "version": torch.__version__,
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_version": torch.version.cuda,
            }
        )

        if torch_info["cuda_available"]:
            try:
                torch_info["device_count"] = int(torch.cuda.device_count())
            except Exception:
                torch_info["device_count"] = 0
            try:
                if int(torch.cuda.device_count()) > 0:
                    torch_info["device_name"] = torch.cuda.get_device_name(0)
            except Exception:
                pass
        return TorchInfo(**torch_info)
    except Exception as exc:
        torch_info["available"] = False
        torch_info["note"] = f"torch probe failed: {exc}"
        return TorchInfo(**torch_info)


def _probe_gpu_info() -> list[GpuInfo]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return []
        gpus: list[GpuInfo] = []
        for line in proc.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 3:
                continue
            name, driver_version, memory_total = parts
            try:
                memory_mb = int(memory_total.replace(",", ""))
            except ValueError:
                continue
            gpus.append(
                GpuInfo(
                    name=name,
                    driver_version=driver_version,
                    memory_mb=memory_mb,
                )
            )
        return gpus
    except Exception:
        return []


def _probe_binary_path(binary_name: str) -> dict[str, str | None]:
    declared = os.getenv(f"AURORA_{binary_name.upper()}_BINARY", "")
    detected = shutil.which("ffmpeg") if binary_name.lower() == "ffmpeg" else None
    explicit_path = declared.strip() or None

    path = None
    source = "missing"
    if explicit_path and Path(explicit_path).exists():
        path = str(Path(explicit_path))
        source = "env"
    elif detected:
        path = detected
        source = "path"

    return {"name": binary_name, "source": source, "path": path}


_load_dotenv(_paths.project_root / ".env")


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "service": "aurora-voice-lab",
        "mode": "mvp",
        "engines": [item["name"] for item in list_tts_engines() if item["available"]],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/runtime", response_model=RuntimeInfo)
async def runtime() -> RuntimeInfo:
    ffmpeg = _probe_binary_path("ffmpeg")
    gpu_info = _probe_gpu_info()
    return RuntimeInfo(
        service="aurora-voice-lab",
        mode="mvp",
        timestamp=datetime.now(timezone.utc).isoformat(),
        platform=RuntimePlatformInfo(
            system=platform.system(),
            release=platform.release(),
            architecture=platform.machine(),
            python=platform.python_version(),
            cpu_count=os.cpu_count(),
        ),
        binaries={
            "ffmpeg": BinaryInfo(
                name=ffmpeg["name"],
                source=ffmpeg["source"],
                path=ffmpeg["path"],
            ),
            "configured_experimental": os.getenv("AURORA_EXPERIMENTAL_TTS", "0"),
        },
        gpu={"nvidia_smi_detected": bool(gpu_info), "gpus": gpu_info},
        torch=_probe_torch_runtime(),
    )


@app.get("/profiles")
async def list_profiles() -> list[VoiceProfileResponse]:
    return [_to_profile_response(profile) for profile in _service.profile_manager.list_all()]


@app.get("/profiles/{profile_id}")
async def get_profile(profile_id: str) -> VoiceProfileResponse:
    profile = _service.profile_manager.get(profile_id)
    return _to_profile_response(profile)


@app.get("/engines", response_model=list[EngineInfo])
async def list_engines() -> list[EngineInfo]:
    return [EngineInfo(name=item["name"], **{k: v for k, v in item.items() if k != "name"}) for item in list_tts_engines()]


@app.post("/voices", response_model=CreateProfileResponse)
async def create_voice(
    voice_name: str = Form(...),
    speaker_id: str = Form(...),
    consent_status: bool = Form(...),
    consent_date: str = Form(...),
    source_type: str = Form(...),
    source_uri: str = Form(...),
    training_mode: str = Form(TrainingMode.INSTANT.value),
    rights_note: str = Form(""),
    allowed_use: str = Form("private"),
    commercial_use_allowed: bool = Form(False),
    model_training_allowed: bool = Form(False),
    expires_at: str | None = Form(None),
    source_file: UploadFile | None = File(None),
) -> CreateProfileResponse:
    if source_type in {"local_audio", "local_video"} and source_file is None:
        raise HTTPException(status_code=400, detail="source_file required for local source_type")

    if training_mode not in {m.value for m in TrainingMode}:
        raise HTTPException(status_code=400, detail=f"Invalid training_mode: {training_mode}")

    if source_file is not None:
        raw_dir = _paths.raw_dir
        raw_dir.mkdir(parents=True, exist_ok=True)
        safe_filename = Path(source_file.filename or "upload.bin").name
        suffix = Path(safe_filename).suffix.lower() or ".bin"
        temp_path = raw_dir / f"upload_{uuid4().hex}_{uuid4().hex[:8]}{suffix}"
        async with asyncio.Lock():
            content = await source_file.read()
            temp_path.write_bytes(content)

        profile = _service.create_profile_from_upload_file(
            upload_path=temp_path,
            voice_name=voice_name,
            speaker_id=speaker_id,
            consent_status=consent_status,
            consent_date=consent_date,
            rights_note=rights_note,
            allowed_use=allowed_use,
            commercial_use_allowed=commercial_use_allowed,
            model_training_allowed=model_training_allowed,
            expires_at=expires_at,
            training_mode=training_mode,
            ffmpeg_binary=_resolve_ffmpeg_binary(),
        )
        return CreateProfileResponse(
            profile_id=profile.profile_id,
            voice_name=profile.voice_name,
            status=_evaluate_profile_status(profile.quality_score),
            manifest_path=profile.manifest_path,
            quality_score=profile.quality_score,
            created_at=profile.created_at,
        )

    # url or direct upload with no file path
    profile = _service.create_profile_from_source(
        voice_name=voice_name,
        speaker_id=speaker_id,
        consent_status=consent_status,
        consent_date=consent_date,
        source_type=source_type,
        source_uri=source_uri,
        rights_note=rights_note,
        allowed_use=allowed_use,
        commercial_use_allowed=commercial_use_allowed,
        model_training_allowed=model_training_allowed,
        expires_at=expires_at,
        training_mode=training_mode,
        ffmpeg_binary=_resolve_ffmpeg_binary(),
    )
    return CreateProfileResponse(
        profile_id=profile.profile_id,
        voice_name=profile.voice_name,
        status=_evaluate_profile_status(profile.quality_score),
        manifest_path=profile.manifest_path,
        quality_score=profile.quality_score,
        created_at=profile.created_at,
    )


@app.post("/tts/generate", response_model=TTSResponse)
async def tts_generate(payload: TTSRequest) -> TTSResponse:
    try:
        result = _service.generate_tts(
            profile_id=payload.voice_profile_id,
            text=payload.text,
            engine_name=payload.engine,
            controls=_build_rate_volume(payload),
            engine_config={"rate": payload.rate or 170, "volume": payload.volume or 0.9},
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return TTSResponse(**result)


def run_server() -> None:
    import uvicorn

    host = os.getenv("AURORA_HOST", "127.0.0.1")
    port = int(os.getenv("AURORA_PORT", "7860"))
    uvicorn.run(app, host=host, port=port, reload=True)
