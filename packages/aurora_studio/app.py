from __future__ import annotations

import logging
import os
import secrets
import subprocess
import time
from contextlib import asynccontextmanager
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.types import ASGIApp, Receive, Scope, Send

from . import __version__
from .audio import EXTENSIONS
from .config import MODELS, Settings
from .service import Studio
from .extensions import Extensions
from .store import new_id
from .resources import resource_snapshot, require_space
from .device import compute_status, check_runtimes, set_preference
from .workshop import WorkshopTestRequest, WorkshopContinueRequest
from .pipeline_workshop import PipelineWorkshop as Projects, install_routes


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class VoiceRequest(Schema):
    name: str = Field(min_length=1, max_length=80)
    media_id: str
    language: Literal["ko", "en", "ja", "zh"] = "ko"
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    transcript: str = Field(default="", max_length=2000)
    consent: bool
    single_speaker: bool
    rights_note: str = Field(min_length=1, max_length=1000)
    allowed_use: str = Field(default="private", max_length=200)
    commercial_use_allowed: bool = False
    model_training_allowed: bool = False
    expires_at: str | None = None
    parent_voice_id: str | None = None

    @field_validator("expires_at")
    @classmethod
    def expiry(cls, value: str | None) -> str | None:
        if value:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                raise ValueError("Expiry must include a timezone.")
        return value


class GenerateRequest(Schema):
    text: str = Field(min_length=1, max_length=3000)
    model_id: Literal["qwen-base", "qwen-custom", "qwen-base-hq", "qwen-custom-hq"] = "qwen-custom"
    voice_id: str | None = None
    language: Literal["ko", "en", "ja", "zh"] = "ko"
    speed: float = Field(default=1, ge=0.7, le=1.4)
    pitch: float = Field(default=0, ge=-6, le=6)
    gain_db: float = Field(default=0, ge=-12, le=6)
    pause_ms: int = Field(default=250, ge=0, le=2000)
    instruction: str = Field(default="", max_length=300)
    seed: int = Field(default=42, ge=0, le=2147483000)
    normalize: bool = True
    evaluate: bool = True
    memory_safe: bool = True


class BodyTooLarge(Exception):
    pass


class AnalysisRequest(Schema):
    language: Literal['ko','en','ja','zh'] = 'ko'
    speakers: int = Field(default=1, ge=1, le=8)


class ConversionRequest(Schema):
    media_id: str
    voice_id: str
    mode: Literal['voice','singing','cover'] = 'voice'
    steps: int = Field(default=30, ge=4, le=100)
    key: int = Field(default=0, ge=-12, le=12)
    auto_key: bool = False
    similarity: float = Field(default=.7, ge=0, le=1)
    vocal_db: float = Field(default=0, ge=-18, le=6)
    instrumental_db: float = Field(default=-3, ge=-18, le=6)
    training_id: str | None = None


class DatasetRequest(Schema):
    name: str = Field(min_length=1, max_length=80)
    media_id: str
    voice_id: str
    speaker: str | None = None
    language: Literal['ko','en','ja','zh'] = 'ko'
    mode: Literal['quick'] = 'quick'
    quality_threshold: float = Field(default=50, ge=0, le=100)
    single_speaker_confirmed: bool


class TrainingRequest(Schema):
    name: str = Field(min_length=1, max_length=80)
    dataset_id: str
    mode: Literal['voice','singing'] = 'voice'
    steps: int = Field(default=1000, ge=1, le=20000)
    learning_rate: float = Field(default=.00001, ge=.0000001, le=.001)
    save_every: int = Field(default=50, ge=1, le=500)
    seed: int = Field(default=42, ge=0, le=2147483000)
    resume_id: str | None = None
    warm_start_id: str | None = None
    augment: bool = False


class ComputeRequest(Schema):
    mode: Literal['auto', 'cuda'] = 'cuda'


class ProjectRequest(Schema):
    name: str = Field(min_length=1, max_length=80)
    voice_id: str


class ProjectSource(Schema):
    media_id: str
    speaker: str | None = None


class ProjectSourcesRequest(Schema):
    sources: list[ProjectSource] = Field(min_length=1, max_length=50)
    quality_threshold: float = Field(default=50, ge=0, le=100)
    single_speaker_confirmed: bool


class ProjectTrainingRequest(Schema):
    mode: Literal['voice', 'singing'] = 'voice'
    steps: int = Field(default=500, ge=1, le=20000)
    learning_rate: float = Field(default=.00001, ge=.0000001, le=.001)
    save_every: int = Field(default=25, ge=1, le=500)
    seed: int = Field(default=42, ge=0, le=2147483000)
    warm_start_id: str | None = None
    augment: bool = False


class LocalBoundary:
    def __init__(self, app: ASGIApp, token: str, max_bytes: int):
        self.app, self.token, self.max_bytes = app, token, max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {key.decode().lower(): value.decode() for key, value in scope.get("headers", [])}
        host = headers.get("host", "")
        try:
            parsed = urlsplit("http://" + host)
            if parsed.hostname not in {"127.0.0.1", "localhost", "::1"} or parsed.username or parsed.password:
                raise ValueError
        except ValueError:
            await JSONResponse({"detail": "Local access only."}, 403)(scope, receive, send)
            return
        origin = headers.get("origin")
        if origin and origin not in {"http://" + host, "https://" + host}:
            await JSONResponse({"detail": "Cross-origin access is not allowed."}, 403)(scope, receive, send)
            return
        if scope["method"] not in {"GET", "HEAD", "OPTIONS"}:
            if not secrets.compare_digest(headers.get("x-aurora-token", ""), self.token):
                await JSONResponse({"detail": "Refresh the studio page and try again."}, 403)(scope, receive, send)
                return
        total = 0

        async def limited_receive() -> dict[str, Any]:
            nonlocal total
            message = await receive()
            if message["type"] == "http.request":
                total += len(message.get("body", b""))
                if total > self.max_bytes + 1024 * 1024:
                    raise BodyTooLarge
            return message

        async def secure_send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).extend([
                    (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"cross-origin-resource-policy", b"same-origin"),
                    (b"content-security-policy", b"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"),
                ])
            await send(message)
        try:
            await self.app(scope, limited_receive, secure_send)
        except BodyTooLarge:
            await JSONResponse({"detail": "Upload exceeds the 250 MB limit."}, 413)(scope, receive, send)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.default()
    studio = Studio(settings)
    extensions = Extensions(studio)
    projects = Projects(studio, extensions)
    for run in studio.store.list('training', 100000):
        if run.get('status') == 'running':
            studio.store.update('training', run['id'], status='interrupted')
    token = secrets.token_urlsafe(32)
    logger = logging.getLogger("aurora")
    if not logger.handlers:
        handler = RotatingFileHandler(settings.data_dir / "logs" / "app.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("studio_started version=%s", __version__)
        yield
        studio.jobs.shutdown()
        studio.models.unload()
        logger.info("studio_stopped")

    app = FastAPI(title="AURORA Voice Lab Studio", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.studio = studio
    app.add_middleware(LocalBoundary, token=token, max_bytes=settings.max_upload_bytes)

    @app.exception_handler(ValueError)
    async def value_error(request: Request, exc: ValueError):
        return JSONResponse({"detail": str(exc)}, 400)

    @app.exception_handler(KeyError)
    async def missing_record(request: Request, exc: KeyError):
        return JSONResponse({"detail": "Record not found."}, 404)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # Keep rejected transcripts out of error payloads and access logs.
        return JSONResponse({"detail": [{"field": ".".join(map(str, e["loc"])), "message": e["msg"]}
                                        for e in exc.errors()]}, 422)

    @app.get("/health")
    def health():
        return {"service": "aurora-voice-lab-studio", "version": __version__, "status": "ok", "local_processing": True,
                "instance_id": os.environ.get('AURORA_INSTANCE_ID', 'development')}

    @app.get("/api/session")
    def session():
        return {"token": token, "version": __version__, "local_processing": True}

    @app.post('/api/shutdown', status_code=202)
    def shutdown(request: Request):
        callback = getattr(request.app.state, 'shutdown_callback', None)
        if callback is None:
            raise HTTPException(409, 'This server is managed by its test runner.')
        callback()
        return {'shutting_down': True}

    gpu_cache: dict[str, Any] = {"time": 0, "gpu": None}

    @app.get("/api/status")
    def status():
        if time.monotonic() - gpu_cache["time"] > 8:
            try:
                result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                                        capture_output=True, text=True, timeout=3, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                fields = result.stdout.strip().splitlines()[0].split(",")
                gpu_cache["gpu"] = {"name": fields[0].strip(), "total_mb": int(fields[1]), "used_mb": int(fields[2]), "utilization": int(fields[3])}
            except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
                gpu_cache["gpu"] = None
            gpu_cache["time"] = time.monotonic()
        return {"gpu": gpu_cache["gpu"], "loaded_model": studio.models.loaded_id, "device": studio.models.device,
                "compute": compute_status(settings.data_dir, studio.store),
                "models": studio.models.list(), "version": __version__, "local_processing": True,
                "resources": resource_snapshot(settings.data_dir, settings.model_dir),
                "capabilities": {"tts": True, "zero_shot_clone": True, "fine_tuning": extensions.available(),
                                 "voice_conversion": extensions.available(), "singing_conversion": extensions.available(), "diarization": extensions.available(),
                                 "realtime_conversion": False}}

    @app.get("/api/models")
    def models():
        return studio.models.list()

    @app.get('/api/compute')
    def get_compute():
        return compute_status(settings.data_dir, studio.store)

    @app.post('/api/compute')
    def update_compute(body: ComputeRequest):
        return set_preference(settings.data_dir, body.mode)

    @app.post('/api/compute/check', status_code=202)
    def check_compute():
        return studio.jobs.submit('gpu_check', 'GPU 연산 진단',
            lambda ctx: check_runtimes(settings.data_dir, extensions.vc_python, ctx))

    @app.get('/api/projects')
    def list_projects():
        return [projects.summary(p['id']) for p in studio.store.list('projects', 100000)]

    @app.post('/api/projects', status_code=201)
    def create_project(body: ProjectRequest):
        return projects.create(body.model_dump())

    @app.get('/api/projects/{identifier}')
    def get_project(identifier: str):
        return projects.summary(identifier)

    @app.post('/api/projects/{identifier}/sources', status_code=202)
    def add_project_sources(identifier: str, body: ProjectSourcesRequest):
        projects.authorized(identifier)
        return studio.jobs.submit('project_data', '프로젝트 녹음 추가 · 데이터 정제',
            lambda ctx: projects.add(identifier, body.model_dump(), ctx))

    @app.post('/api/projects/{identifier}/train', status_code=202)
    def train_project(identifier: str, body: ProjectTrainingRequest):
        projects.authorized(identifier)
        return studio.jobs.submit('training', '누적 데이터로 목소리 학습',
            lambda ctx: projects.train(identifier, body.model_dump(), ctx))

    @app.post('/api/projects/{identifier}/test', status_code=202)
    def workshop_test(identifier: str, body: WorkshopTestRequest):
        projects.authorized(identifier)
        return studio.jobs.submit('conversion', '학습 목소리 미리듣기 · 노래 변환',
            lambda ctx: projects.test(identifier, body.model_dump(), ctx))

    @app.post('/api/projects/{identifier}/continue', status_code=202)
    def workshop_continue(identifier: str, body: WorkshopContinueRequest):
        projects.authorized(identifier)
        return studio.jobs.submit('training', '누적 데이터로 목소리 학습',
            lambda ctx: projects.continue_training(identifier, body.model_dump(), ctx))

    @app.post('/api/projects/{identifier}/training/{run_id}/compare', status_code=202)
    def compare_project(identifier: str, run_id: str):
        projects.authorized(identifier)
        return studio.jobs.submit('comparison', '같은 구간으로 학습 전후 비교',
            lambda ctx: projects.compare(identifier, run_id, ctx))

    @app.post('/api/projects/{identifier}/training/{run_id}/export', status_code=202)
    def export_project(identifier: str, run_id: str):
        projects.authorized(identifier)
        return studio.jobs.submit('model_export', '학습 모델 ZIP 준비',
            lambda ctx: projects.export(identifier, run_id, ctx))

    @app.get('/api/projects/{identifier}/exports/{export_id}')
    def download_project_model(identifier: str, export_id: str):
        path = projects.export_path(identifier, export_id)
        if not path.is_file():
            raise HTTPException(404, '내보낸 파일이 없습니다.')
        return FileResponse(path, media_type='application/zip', filename=f'aurora-voice-model-{export_id}.zip')

    @app.post("/api/models/{model_id}/install", status_code=202)
    def install_model(model_id: str):
        studio.models.directory(model_id)
        return studio.jobs.submit("model_install", MODELS[model_id]["name"], lambda ctx: studio.models.install(model_id, ctx))

    @app.post("/api/models/{model_id}/verify", status_code=202)
    def verify_model(model_id: str):
        studio.models.directory(model_id)
        return studio.jobs.submit("model_verify", MODELS[model_id]["name"], lambda ctx: studio.models.verify(model_id, ctx))

    @app.post("/api/models/unload", status_code=202)
    def unload_model():
        return studio.jobs.submit("unload", "Release model memory", lambda ctx: studio.models.unload())

    @app.post("/api/media", status_code=202)
    async def upload(file: Annotated[UploadFile, File()]):
        require_space(settings.data_dir, 32*1024**2)
        name = Path((file.filename or "audio.wav").replace("\\", "/")).name[:160]
        extension = Path(name).suffix.lower()
        if extension not in EXTENSIONS:
            raise HTTPException(415, "Unsupported audio/video file extension.")
        path = settings.data_dir / "media" / ("incoming-" + new_id() + extension)
        size = 0
        try:
            with path.open("xb") as stream:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > settings.max_upload_bytes:
                        raise HTTPException(413, "File exceeds the 250 MB limit.")
                    stream.write(chunk)
            if size < 16:
                raise HTTPException(400, "The file is empty or truncated.")
            return studio.jobs.submit("import", name, lambda ctx: studio.import_media(path, name, ctx))
        except Exception:
            path.unlink(missing_ok=True)
            raise
        finally:
            await file.close()

    @app.get("/api/media")
    def media_list():
        return studio.store.list("media")

    @app.get("/api/media/{identifier}")
    def media_record(identifier: str):
        return studio.store.get("media", identifier)

    @app.get("/api/media/{identifier}/audio")
    def audio_file(identifier: str, format: Literal["wav", "flac", "json"] = "wav", download: bool = False):
        row = studio.store.get("media", identifier)
        path = studio.media_path(row["id"], "." + format)
        if not path.is_file():
            raise HTTPException(404, "This export is not available.")
        content_type = {"wav": "audio/wav", "flac": "audio/flac", "json": "application/json"}[format]
        return FileResponse(path, media_type=content_type, filename=f"aurora-{identifier}.{format}" if download else None)

    @app.get("/api/voices")
    def voices():
        return studio.store.list("voices")

    @app.post("/api/voices", status_code=201)
    def create_voice(body: VoiceRequest):
        return studio.create_voice(body.model_dump())

    @app.post("/api/voices/{identifier}/revoke")
    def revoke_voice(identifier: str):
        return studio.store.update("voices", identifier, consent_status=False)

    @app.post("/api/generate", status_code=202)
    def generate(body: GenerateRequest):
        if body.voice_id:
            studio.get_voice_for_use(body.voice_id)
        return studio.jobs.submit("tts", body.text[:45], lambda ctx: studio.generate(body.model_dump(), ctx))

    @app.get("/api/results")
    def results():
        return studio.store.list("results")

    @app.post('/api/media/{identifier}/analyze', status_code=202)
    def advanced_analysis(identifier: str, body: AnalysisRequest):
        media = studio.store.get('media', identifier)
        return studio.jobs.submit('analysis', media['name'], lambda ctx: extensions.analyze_media(identifier, body.language, body.speakers, ctx))

    @app.post('/api/convert', status_code=202)
    def convert(body: ConversionRequest):
        studio.get_voice_for_use(body.voice_id)
        studio.store.get('media', body.media_id)
        return studio.jobs.submit('conversion', body.mode + ' conversion', lambda ctx: extensions.convert(body.model_dump(), ctx))

    @app.get('/api/datasets')
    def datasets():
        return studio.store.list('datasets')

    @app.post('/api/results/{identifier}/evaluate', status_code=202)
    def evaluate_result(identifier: str):
        row = studio.store.get('results', identifier)
        return studio.jobs.submit('evaluation', row['text'][:45], lambda ctx: extensions.evaluate_result(identifier, ctx))

    @app.post('/api/datasets', status_code=202)
    def build_dataset(body: DatasetRequest):
        return studio.jobs.submit('dataset', body.name, lambda ctx: extensions.create_dataset(body.model_dump(), ctx))

    @app.get('/api/training')
    def training_runs():
        return studio.store.list('training')

    @app.post('/api/training', status_code=202)
    def train(body: TrainingRequest):
        return studio.jobs.submit('training', body.name, lambda ctx: extensions.train(body.model_dump(), ctx))

    @app.post('/api/training/{identifier}/stop')
    def stop_training(identifier: str):
        row = studio.store.get('training', identifier)
        directory = settings.data_dir / 'training' / row['id']
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'stop').touch()
        return {'stop_requested': True, 'checkpoint_after_current_step': True}

    @app.get("/api/jobs")
    def jobs():
        return studio.store.list("jobs")

    @app.get("/api/jobs/{identifier}")
    def job(identifier: str):
        return studio.store.get("jobs", identifier)

    @app.post("/api/jobs/{identifier}/cancel")
    def cancel_job(identifier: str):
        return studio.jobs.cancel(identifier)

    if settings.web_dir.exists():
        app.mount("/", StaticFiles(directory=settings.web_dir, html=True), name="studio")
    install_routes(app, projects)
    return app
