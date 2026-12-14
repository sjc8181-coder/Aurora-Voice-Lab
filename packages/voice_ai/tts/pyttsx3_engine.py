from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from voice_ai.tts.base import BaseVoiceEngine


class Pyttsx3Engine(BaseVoiceEngine):
    """Windows-first local fallback engine."""

    name = "pyttsx3"

    @staticmethod
    def is_available() -> bool:
        try:
            import pyttsx3
            return True
        except Exception:
            return False

    def __init__(self, voice_name: str | None = None, rate: int = 170, volume: float = 0.9) -> None:
        self.voice_name = voice_name
        self.rate = rate
        self.volume = volume
        try:
            import pyttsx3
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "pyttsx3 is required but not installed. Run `pip install pyttsx3` or setup script."
            ) from exc
        self._pyttsx3 = pyttsx3
        self._engine = None

    def load(self) -> None:
        self._engine = self._pyttsx3.init()
        if self.voice_name:
            voices = self._engine.getProperty("voices")
            target = next((v for v in voices if self.voice_name.lower() in v.name.lower()), None)
            if target is not None:
                self._engine.setProperty("voice", target.id)
        self._engine.setProperty("rate", self.rate)
        self._engine.setProperty("volume", self.volume)

    def get_capabilities(self) -> Dict[str, Any]:
        return {
            "zero_shot": True,
            "korean": True,
            "emotion_control": False,
            "realtime": False,
            "requires_gpu": False,
        }

    def infer(self, text: str, out_path: Path, voice_profile_id: str, controls: Dict[str, Any] | None = None) -> Dict[str, Any]:
        if self._engine is None:
            self.load()
        if not text.strip():
            raise ValueError("Input text is empty")
        controls = controls or {}

        rate = int(controls.get("rate", self.rate))
        volume = float(controls.get("volume", self.volume))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self._engine.setProperty("rate", rate)
        self._engine.setProperty("volume", max(0.0, min(1.0, volume)))
        self._engine.save_to_file(text, str(out_path))
        self._engine.runAndWait()

        return {
            "engine": self.name,
            "voice_profile_id": voice_profile_id,
            "output_path": str(out_path),
            "controls": controls,
        }
