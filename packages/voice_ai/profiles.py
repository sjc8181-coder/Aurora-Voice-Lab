"""Voice profile records and store."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict


class TrainingMode(str, Enum):
    INSTANT = "instant"
    QUICK = "quick"
    HIGH_FIDELITY = "high_fidelity"
    STUDIO = "studio"


@dataclass
class VoiceProfile:
    profile_id: str
    speaker_id: str
    voice_name: str
    consent_status: bool
    consent_date: str
    source_type: str
    source_uri: str
    rights_note: str
    allowed_use: str
    commercial_use_allowed: bool
    model_training_allowed: bool
    expires_at: str | None
    provenance_hash: str
    training_mode: str
    created_at: str
    manifest_path: str
    audio_path: str
    quality_score: float
    language_hint: str | None = None

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)


class VoiceProfileManager:
    """Persist and load VoiceProfile JSON artifacts."""

    def __init__(self, profile_dir: Path) -> None:
        self.profile_dir = profile_dir

    def create_profile(
        self,
        *,
        speaker_id: str,
        voice_name: str,
        consent_status: bool,
        consent_date: str,
        source_type: str,
        source_uri: str,
        rights_note: str,
        allowed_use: str,
        commercial_use_allowed: bool,
        model_training_allowed: bool,
        expires_at: str | None,
        training_mode: TrainingMode,
        manifest_path: str,
        audio_path: str,
        quality_score: float,
        language_hint: str | None = None,
    ) -> VoiceProfile:
        if consent_status is not True:
            raise ValueError("Cannot create profile without explicit consent.")

        profile_id = f"{uuid.uuid4()}"
        provenance_source = f"{speaker_id}|{voice_name}|{source_uri}|{audio_path}|{consent_date}"
        provenance_hash = hashlib.sha256(provenance_source.encode("utf-8")).hexdigest()

        profile = VoiceProfile(
            profile_id=profile_id,
            speaker_id=speaker_id,
            voice_name=voice_name,
            consent_status=consent_status,
            consent_date=consent_date,
            source_type=source_type,
            source_uri=source_uri,
            rights_note=rights_note,
            allowed_use=allowed_use,
            commercial_use_allowed=commercial_use_allowed,
            model_training_allowed=model_training_allowed,
            expires_at=expires_at,
            provenance_hash=provenance_hash,
            training_mode=training_mode.value,
            created_at=datetime.now(timezone.utc).isoformat(),
            manifest_path=manifest_path,
            audio_path=audio_path,
            quality_score=quality_score,
            language_hint=language_hint,
        )

        self.profile_dir.mkdir(parents=True, exist_ok=True)
        with (self.profile_dir / f"{profile_id}.json").open("w", encoding="utf-8") as fp:
            json.dump(profile.to_json(), fp, ensure_ascii=False, indent=2)
        return profile

    def get(self, profile_id: str) -> VoiceProfile:
        file_path = self.profile_dir / f"{profile_id}.json"
        if not file_path.exists():
            raise FileNotFoundError(f"Profile not found: {profile_id}")
        with file_path.open("r", encoding="utf-8") as fp:
            data = json.load(fp)
        return VoiceProfile(**data)

    def list_all(self) -> list[VoiceProfile]:
        profiles: list[VoiceProfile] = []
        for path in sorted(self.profile_dir.glob("*.json")):
            with path.open("r", encoding="utf-8") as fp:
                data = json.load(fp)
            profiles.append(VoiceProfile(**data))
        return profiles
