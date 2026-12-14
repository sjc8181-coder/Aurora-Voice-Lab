"""TTS engine interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict


class BaseVoiceEngine(ABC):
    name: str = "base"

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def train(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError("train not implemented")

    def fine_tune(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError("fine_tune not implemented")

    def convert(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError("convert not implemented")

    def evaluate(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError("evaluate not implemented")

    def export(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError("export not implemented")

    @abstractmethod
    def infer(
        self,
        text: str,
        out_path: Path,
        voice_profile_id: str,
        controls: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def get_capabilities(self) -> Dict[str, Any]:
        raise NotImplementedError
