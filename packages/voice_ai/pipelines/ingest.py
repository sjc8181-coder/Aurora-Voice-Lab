"""Ingestion -> preprocessing -> voice profile pipeline for MVP."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

from voice_ai.audio.media import is_audio_file, is_supported_file, is_video_file, normalize_to_wav16k_mono
from voice_ai.audio.quality import waveform_quality_score
from voice_ai.profiles import TrainingMode, VoiceProfile, VoiceProfileManager


def preprocess_to_manifest(
    source_path: Path,
    workspace_dir: Path,
    ffmpeg_binary: str = "ffmpeg",
) -> tuple[str, dict]:
    if not is_supported_file(source_path):
        raise ValueError(f"Unsupported file extension: {source_path.suffix}")

    normalized_path = workspace_dir / f"{uuid.uuid4()}.wav"
    if is_audio_file(source_path) or is_video_file(source_path):
        normalize_to_wav16k_mono(source_path, normalized_path, ffmpeg_binary=ffmpeg_binary)
    else:
        raise ValueError("Unsupported source kind")

    signal, sr = sf.read(normalized_path)
    signal = np.asarray(signal, dtype=np.float32)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)

    quality = waveform_quality_score(signal, sr)
    duration = float(len(signal) / sr) if sr > 0 else 0.0

    manifest = {
        "audio_path": str(normalized_path),
        "duration_sec": duration,
        "sample_rate": sr,
        "channels": 1,
        "num_samples": int(len(signal)),
        "quality_score": quality,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_extension": source_path.suffix.lower(),
    }
    return str(normalized_path), manifest


def create_profile(
    *,
    manager: VoiceProfileManager,
    profile_args: dict,
    source_path: Path,
    workspace_dir: Path,
    ffmpeg_binary: str = "ffmpeg",
    language_hint: str | None = None,
) -> VoiceProfile:
    manifest_audio_path, manifest = preprocess_to_manifest(
        source_path=source_path,
        workspace_dir=workspace_dir,
        ffmpeg_binary=ffmpeg_binary,
    )
    manifest_path = workspace_dir / f"{uuid.uuid4()}.manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=False, indent=2)

    training_mode = TrainingMode(profile_args.get("training_mode", TrainingMode.INSTANT.value))
    return manager.create_profile(
        speaker_id=profile_args["speaker_id"],
        voice_name=profile_args["voice_name"],
        consent_status=bool(profile_args["consent_status"]),
        consent_date=profile_args["consent_date"],
        source_type=profile_args["source_type"],
        source_uri=profile_args["source_uri"],
        rights_note=profile_args.get("rights_note", ""),
        allowed_use=profile_args.get("allowed_use", "private"),
        commercial_use_allowed=bool(profile_args.get("commercial_use_allowed", False)),
        model_training_allowed=bool(profile_args.get("model_training_allowed", False)),
        expires_at=profile_args.get("expires_at"),
        training_mode=training_mode,
        manifest_path=str(manifest_path),
        audio_path=manifest_audio_path,
        quality_score=float(manifest["quality_score"]),
        language_hint=language_hint,
    )
