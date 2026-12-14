from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class CreateProfileResponse(BaseModel):
    profile_id: str
    voice_name: str
    status: str
    manifest_path: str
    quality_score: float
    created_at: str


class VoiceProfileResponse(BaseModel):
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
    language_hint: str | None


class EngineInfo(BaseModel):
    name: str
    display_name: str
    available: bool
    description: str
    experimental: bool = False
    requires_checkpoint: bool = False
    checkpoint_env_var: str | None = None


class TTSRequest(BaseModel):
    voice_profile_id: str
    text: str = Field(min_length=1, max_length=2000)
    engine: str = "pyttsx3"
    rate: Optional[float] = None
    volume: Optional[float] = None


class TTSResponse(BaseModel):
    output_path: str
    profile_id: str
    engine: str
    engine_capabilities: Dict[str, Any]
    created_at: str
    provenance: Dict[str, Any]


class BinaryInfo(BaseModel):
    name: str
    source: str
    path: str | None


class GpuInfo(BaseModel):
    name: str
    driver_version: str
    memory_mb: int


class TorchInfo(BaseModel):
    available: bool = False
    version: str | None = None
    cuda_available: bool = False
    cuda_version: str | None = None
    device_count: int | None = None
    device_name: str | None = None
    note: str | None = None


class RuntimePlatformInfo(BaseModel):
    system: str
    release: str
    architecture: str
    python: str
    cpu_count: int | None


class RuntimeInfo(BaseModel):
    service: str
    mode: str
    timestamp: str
    platform: RuntimePlatformInfo
    binaries: Dict[str, BinaryInfo | str]
    gpu: Dict[str, Any]
    torch: TorchInfo
