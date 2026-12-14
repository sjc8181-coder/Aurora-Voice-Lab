from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from . import __version__
from .audio import analyze, extract_reference, normalize, process_audio, sha256
from .config import MODELS, Settings
from .jobs import JobContext, JobQueue
from .models import ModelManager
from .resources import choose_model, require_space, write_audio_atomic
from .store import Store, new_id, utcnow, valid_id
from .text import normalize_text, split_sentences


class Studio:
    def __init__(self, settings: Settings, enable_queue: bool = True):
        settings.prepare()
        self.settings = settings
        self.store = Store(settings.database)
        self.models = ModelManager(settings)
        self.jobs = JobQueue(self.store) if enable_queue else None

    def media_path(self, identifier: str, suffix: str = ".wav") -> Path:
        identifier = valid_id(identifier)
        if suffix not in {".wav", ".flac", ".json", ".source.wav"}:
            raise ValueError("Unsupported export format.")
        return self.settings.data_dir / "media" / (identifier + suffix)

    def import_media(self, source: Path, name: str, ctx: JobContext) -> dict[str, Any]:
        identifier = new_id()
        destination = self.media_path(identifier)
        try:
            ctx.progress(10, "decoding_audio")
            source_hash = sha256(source)
            normalize(source, destination, self.settings.max_audio_seconds)
            duration = sf.info(destination).duration
            require_space(self.settings.data_dir, int(duration*48000*2*3))
            # Retain a stereo/full-band intermediate for covers; analysis/reference audio stays compact.
            normalize(source, self.media_path(identifier, '.source.wav'), self.settings.max_audio_seconds, sample_rate=48000, channels=2)
            ctx.progress(65, "analyzing_audio")
            analysis = analyze(destination)
            ctx.check()
            return self.store.put("media", {"id": identifier, "name": name, "kind": "upload",
                                           "source_sha256": source_hash, "sha256": sha256(destination),
                                           "analysis": analysis, "source_audio_available": True,
                                           "audio_url": f"/api/media/{identifier}/audio"})
        except Exception:
            destination.unlink(missing_ok=True)
            self.media_path(identifier, '.source.wav').unlink(missing_ok=True)
            raise
        finally:
            source.unlink(missing_ok=True)

    def create_voice(self, body: dict[str, Any]) -> dict[str, Any]:
        if not body["consent"] or not body["single_speaker"]:
            raise ValueError("Confirm voice rights and select a single speaker before creating a voice.")
        if body.get("expires_at") and datetime.fromisoformat(body["expires_at"].replace("Z", "+00:00")).astimezone(timezone.utc) <= datetime.now(timezone.utc):
            raise ValueError("The voice permission has already expired.")
        media = self.store.get("media", body["media_id"])
        identifier = new_id()
        reference_id = new_id()
        path = self.media_path(reference_id)
        analysis = extract_reference(self.media_path(media["id"]), path, body["start"], body["end"])
        if analysis["signal_score"] < 35:
            path.unlink(missing_ok=True)
            raise ValueError("The reference signal is too weak or heavily clipped. Choose a cleaner recording.")
        digest = sha256(path)
        family = identifier
        version = 1
        if body.get("parent_voice_id"):
            parent = self.store.get("voices", body["parent_voice_id"])
            family = parent.get("family_id", parent["id"])
            version = max([v.get("version", 1) for v in self.store.list("voices", 100000)
                           if v.get("family_id", v["id"]) == family], default=1) + 1
        self.store.put("media", {"id": reference_id, "name": body["name"] + " reference", "kind": "reference",
                                 "sha256": digest, "analysis": analysis, "audio_url": f"/api/media/{reference_id}/audio"})
        return self.store.put("voices", {
            "id": identifier, "family_id": family, "version": version, "name": body["name"],
            "media_id": media["id"], "reference_id": reference_id, "start": body["start"], "end": body["end"],
            "language": body["language"], "transcript": body.get("transcript", "").strip(),
            "consent_status": True, "consent_date": utcnow(), "single_speaker_confirmed": True,
            "rights_note": body.get("rights_note", ""), "allowed_use": body.get("allowed_use", "private"),
            "commercial_use_allowed": body.get("commercial_use_allowed", False),
            "model_training_allowed": body.get("model_training_allowed", False),
            "expires_at": body.get("expires_at"), "source_type": "local_upload",
            "source_sha256": media.get("source_sha256", media["sha256"]), "provenance_hash": digest,
            "method": "instant_reference", "signal_score": analysis["signal_score"],
            "reference_url": f"/api/media/{reference_id}/audio",
        })

    def get_voice_for_use(self, identifier: str) -> dict[str, Any]:
        voice = self.store.get("voices", identifier)
        if not voice["consent_status"]:
            raise ValueError("Voice permission has been revoked.")
        if voice.get("expires_at") and datetime.fromisoformat(voice["expires_at"].replace("Z", "+00:00")).astimezone(timezone.utc) <= datetime.now(timezone.utc):
            raise ValueError("Voice permission has expired.")
        return voice

    def generate(self, request: dict[str, Any], ctx: JobContext) -> dict[str, Any]:
        """Isolate GPU runtimes so Windows reclaims commit and CUDA memory after each job."""
        if not self.models.manifest(request["model_id"]):
            raise ValueError("Install the selected model in Model Manager first.")
        request = dict(request)
        requested = request['model_id']
        actual, warning = choose_model(requested, request.get('memory_safe', True), request.get('instruction', ''))
        if not self.models.manifest(actual):
            raise ValueError('메모리 보호에 필요한 0.6B 모델을 모델 관리에서 먼저 설치해 주세요.')
        require_space(self.settings.data_dir, 32*1024**2)
        request.update(model_id=actual, requested_model_id=requested, resource_warning=warning)
        self.store.update('jobs', ctx.id, requested_model_id=requested, effective_model_id=actual, warning=warning)
        directory = self.settings.data_dir / "jobs" / ctx.id
        directory.mkdir(parents=True, exist_ok=True)
        request_path = directory / "request.json"
        result_path = directory / "result.json"
        error_path = directory / "error.json"
        request_path.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        environment["PYTHONIOENCODING"] = "utf-8"
        environment["AURORA_DATA_DIR"] = str(self.settings.data_dir)
        environment["AURORA_MODEL_DIR"] = str(self.settings.model_dir)
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"
        ctx.progress(3, "starting")
        # Runtime diagnostics contain no user text; worker stderr is suppressed to prevent
        # third-party tracebacks from exposing prompts or paths in application logs.
        process = subprocess.Popen([sys.executable, "-m", "aurora_studio.worker", ctx.id], env=environment,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            started = time.monotonic()
            while process.poll() is None:
                ctx.check()
                if time.monotonic() - started > 3600:
                    raise ValueError("Generation exceeded one hour. Split the script into shorter sections.")
                time.sleep(0.2)
            ctx.check()
            if process.returncode or not result_path.is_file():
                if error_path.is_file():
                    failure = json.loads(error_path.read_text(encoding="utf-8"))
                    raise ValueError(failure["message"])
                raise ValueError("The inference worker stopped. Close memory-intensive apps and try again.")
            return json.loads(result_path.read_text(encoding="utf-8"))
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            request_path.unlink(missing_ok=True)

    def generate_local(self, request: dict[str, Any], ctx: JobContext) -> dict[str, Any]:
        model_id = request["model_id"]
        voice = self.get_voice_for_use(request["voice_id"]) if request.get("voice_id") else None
        if MODELS[model_id]["kind"] == "clone" and voice is None:
            raise ValueError("Select a registered voice for the clone model.")
        if MODELS[model_id]["kind"] == "preset" and voice is not None:
            raise ValueError("Choose a clone model to generate with your registered voice.")
        if request.get("instruction") and not MODELS[model_id]["emotion_control"]:
            raise ValueError("Style instructions require the 1.7B Expressive Voices model.")
        original_text = request["text"].strip()
        text = normalize_text(original_text, request["language"] == "ko") if request.get("normalize", True) else original_text
        segments = split_sentences(text)
        if not segments:
            raise ValueError("Enter text to generate.")
        started = time.perf_counter()
        load_seconds = self.models.load(model_id, ctx)
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        prompt = self.models.prepare_voice(voice, self.media_path(voice["reference_id"]), ctx) if voice else None
        chunks = []
        inference_start = time.perf_counter()
        for index, segment in enumerate(segments):
            ctx.progress(15 + int(index / len(segments) * 60), f"generating:{index + 1}/{len(segments)}")
            audio, sr = self.models.generate_segment(segment, request["language"], prompt,
                                                    request.get("instruction", ""), request["seed"] + index, ctx)
            chunks.append(audio)
            if index < len(segments) - 1:
                chunks.append(np.zeros(round(sr * request["pause_ms"] / 1000), dtype=np.float32))
        inference_seconds = time.perf_counter() - inference_start
        ctx.progress(80, "processing_audio")
        wave = process_audio(np.concatenate(chunks), sr, request["speed"], request["pitch"], request["gain_db"])
        identifier = new_id()
        path = self.media_path(identifier)
        write_audio_atomic(path, wave, sr, subtype="PCM_24")
        write_audio_atomic(self.media_path(identifier, ".flac"), wave, sr, subtype="PCM_24")
        ctx.progress(90, "measuring_result")
        analysis = analyze(path)
        similarity = self.models.speaker_similarity(prompt, wave, sr) if request.get("evaluate", True) else None
        ctx.check()
        if voice:
            self.get_voice_for_use(voice["id"])
        metrics = {"device": self.models.device, "load_seconds": round(load_seconds, 3), "inference_seconds": round(inference_seconds, 3),
                   "total_seconds": round(time.perf_counter() - started, 3), "audio_seconds": round(len(wave) / sr, 3),
                   "rtf": round(inference_seconds / max(len(wave) / sr, 0.001), 3),
                   "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3) if torch.cuda.is_available() else None,
                   "speaker_cosine": similarity, "speaker_metric_encoder": "Qwen3-TTS internal speaker encoder; not independent validation",
                   "cer": None, "mos": None, "signal_score": analysis["signal_score"]}
        provenance = {"generated_with": "AURORA Voice Lab", "application_version": __version__,
                      "voice_profile_id": voice["id"] if voice else None, "model": MODELS[model_id]["repo"],
                      "model_revision": MODELS[model_id]["revision"], "creation_time": utcnow(), "provenance_id": identifier,
                      "seed": request["seed"], "reference_hash": voice["provenance_hash"] if voice else None,
                      "audio_sha256": sha256(path), "synthetic": True, "controls": request}
        self.media_path(identifier, ".json").write_text(json.dumps({"provenance": provenance, "metrics": metrics},
                                                               ensure_ascii=False, indent=2), encoding="utf-8")
        self.store.put("media", {"id": identifier, "name": original_text[:50], "kind": "generated", "analysis": analysis,
                                 "sha256": provenance["audio_sha256"], "audio_url": f"/api/media/{identifier}/audio"})
        return self.store.put("results", {"id": identifier, "text": original_text, "normalized_text": text,
                                          "voice_name": voice["name"] if voice else "Studio / " + request["language"],
                                          "voice_id": voice["id"] if voice else None, "model_id": model_id,
                                          "reference_url": voice["reference_url"] if voice else None,
                                          "audio_url": f"/api/media/{identifier}/audio", "metrics": metrics,
                                          "analysis": analysis, "provenance": provenance,
                                          "warning": request.get('resource_warning')})
