from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import uuid
from typing import Any, Dict

from voice_ai.profiles import VoiceProfileManager
from voice_ai.tts.manager import build_engine


def generate_tts(
    profile_id: str,
    text: str,
    output_dir: Path,
    profile_manager: VoiceProfileManager,
    engine_name: str = "pyttsx3",
    engine_config: Dict[str, Any] | None = None,
    controls: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    profile = profile_manager.get(profile_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{profile_id}_{uuid.uuid4()}.wav"

    engine = build_engine(engine_name, engine_config)
    capabilities = engine.get_capabilities()
    result = engine.infer(text=text, out_path=out_path, voice_profile_id=profile_id, controls=controls)
    return {
        "output_path": str(out_path),
        "profile_id": profile.profile_id,
        "voice_name": profile.voice_name,
        "engine": result["engine"],
        "engine_capabilities": capabilities,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "provenance": {
            "generated_with": "aurora-voice-lab-mvp",
            "model_version": engine.name,
            "provenance_id": f"{uuid.uuid4()}",
            "creation_time": datetime.now(timezone.utc).isoformat(),
        },
    }
