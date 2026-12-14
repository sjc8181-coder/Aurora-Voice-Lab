"""Public orchestration service for API and CLI entrypoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from voice_ai.adapters.source import DirectURLAdapter, LocalAudioAdapter, LocalVideoAdapter, get_adapter
from voice_ai.config import AuroraPaths
from voice_ai.pipelines.ingest import create_profile
from voice_ai.pipelines.tts import generate_tts
from voice_ai.profiles import VoiceProfile, VoiceProfileManager


class VoiceStudioService:
    def __init__(self, paths: AuroraPaths) -> None:
        self.paths = paths
        self.paths.ensure_dirs()
        self.profile_manager = VoiceProfileManager(self.paths.profile_dir)

    def create_profile_from_source(
        self,
        *,
        voice_name: str,
        speaker_id: str,
        consent_status: bool,
        consent_date: str,
        source_type: str,
        source_uri: str,
        rights_note: str,
        allowed_use: str,
        commercial_use_allowed: bool,
        model_training_allowed: bool,
        expires_at: str | None,
        training_mode: str,
        ffmpeg_binary: str = "ffmpeg",
        language_hint: str | None = None,
    ) -> VoiceProfile:
        source_adapter = get_adapter(source_type)
        source_asset = source_adapter.fetch(source_uri, self.paths.raw_dir)

        return create_profile(
            manager=self.profile_manager,
            profile_args={
                "speaker_id": speaker_id,
                "voice_name": voice_name,
                "consent_status": consent_status,
                "consent_date": consent_date,
                "source_type": source_type,
                "source_uri": source_uri,
                "rights_note": rights_note,
                "allowed_use": allowed_use,
                "commercial_use_allowed": commercial_use_allowed,
                "model_training_allowed": model_training_allowed,
                "expires_at": expires_at,
                "training_mode": training_mode,
            },
            source_path=Path(source_asset.source_path),
            workspace_dir=self.paths.manifest_dir,
            ffmpeg_binary=ffmpeg_binary,
            language_hint=language_hint,
        )

    def create_profile_from_upload_file(
        self,
        *,
        upload_path: Path,
        voice_name: str,
        speaker_id: str,
        consent_status: bool,
        consent_date: str,
        rights_note: str,
        allowed_use: str,
        commercial_use_allowed: bool,
        model_training_allowed: bool,
        expires_at: str | None,
        training_mode: str,
        ffmpeg_binary: str = "ffmpeg",
        language_hint: str | None = None,
    ) -> VoiceProfile:
        return create_profile(
            manager=self.profile_manager,
            profile_args={
                "speaker_id": speaker_id,
                "voice_name": voice_name,
                "consent_status": consent_status,
                "consent_date": consent_date,
                "source_type": "local_audio",
                "source_uri": str(upload_path),
                "rights_note": rights_note,
                "allowed_use": allowed_use,
                "commercial_use_allowed": commercial_use_allowed,
                "model_training_allowed": model_training_allowed,
                "expires_at": expires_at,
                "training_mode": training_mode,
            },
            source_path=upload_path,
            workspace_dir=self.paths.manifest_dir,
            ffmpeg_binary=ffmpeg_binary,
            language_hint=language_hint,
        )

    def generate_tts(
        self,
        profile_id: str,
        text: str,
        engine_name: str = "pyttsx3",
        controls: Dict[str, Any] | None = None,
        engine_config: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        return generate_tts(
            profile_id=profile_id,
            text=text,
            output_dir=self.paths.tts_dir,
            profile_manager=self.profile_manager,
            engine_name=engine_name,
            engine_config=engine_config,
            controls=controls,
        )
