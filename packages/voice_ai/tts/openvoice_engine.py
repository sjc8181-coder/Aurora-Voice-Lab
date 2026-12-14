from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from voice_ai.tts.base import BaseVoiceEngine
from voice_ai.tts.experimental import is_checkpoint_available, is_experimental_engine_enabled


class OpenVoiceEngine(BaseVoiceEngine):
    name = "openvoice"
    checkpoint_env_var = "AURORA_OPENVOICE_CHECKPOINT_DIR"

    @staticmethod
    def is_available() -> bool:
        return (
            is_experimental_engine_enabled()
            and is_checkpoint_available(OpenVoiceEngine.checkpoint_env_var)
        )

    def __init__(self, **_: Any) -> None:
        if not self.is_available():
            raise RuntimeError(
                "OpenVoice adapter is not enabled. Set AURORA_EXPERIMENTAL_TTS=1 and "
                f"provide a valid {OpenVoiceEngine.checkpoint_env_var} path to enable."
            )
        raise RuntimeError(
            "OpenVoice adapter is not enabled in the current MVP. "
            "Install and wire checkpoints, then extend this module."
        )

    def load(self) -> None:
        return None

    def infer(self, text: str, out_path: Path, voice_profile_id: str, controls: Dict[str, Any] | None = None) -> Dict[str, Any]:
        raise RuntimeError("OpenVoice adapter is not enabled in this MVP.")

    def get_capabilities(self) -> Dict[str, Any]:
        return {
            "zero_shot": True,
            "korean": True,
            "emotion_control": False,
            "realtime": False,
            "requires_gpu": True,
            "requires_checkpoint": True,
            "experimental": True,
            "status": "scaffolded",
        }
