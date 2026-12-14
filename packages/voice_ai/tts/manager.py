from __future__ import annotations

from typing import Dict, List

from voice_ai.tts.base import BaseVoiceEngine
from voice_ai.tts.cosyvoice_engine import CosyVoiceEngine
from voice_ai.tts.pyttsx3_engine import Pyttsx3Engine
from voice_ai.tts.f5tts_engine import F5TTSEngine
from voice_ai.tts.fishspeech_engine import FishSpeechEngine
from voice_ai.tts.openvoice_engine import OpenVoiceEngine

ENGINE_CAPABILITIES = {
    "pyttsx3": {
        "factory": Pyttsx3Engine,
        "display_name": "pyttsx3 (local fallback)",
        "description": "Windows local TTS engine",
        "experimental": False,
        "requires_checkpoint": False,
        "checkpoint_env_var": None,
    },
    "openvoice": {
        "factory": OpenVoiceEngine,
        "display_name": "OpenVoice",
        "description": "Open source zero-shot timbre conversion and voice cloning pipeline",
        "experimental": True,
        "requires_checkpoint": True,
        "checkpoint_env_var": OpenVoiceEngine.checkpoint_env_var,
    },
    "cosyvoice": {
        "factory": CosyVoiceEngine,
        "display_name": "CosyVoice",
        "description": "Multilingual multi-speaker neural TTS pipeline",
        "experimental": True,
        "requires_checkpoint": True,
        "checkpoint_env_var": CosyVoiceEngine.checkpoint_env_var,
    },
    "f5-tts": {
        "factory": F5TTSEngine,
        "display_name": "F5-TTS",
        "description": "Fine-grained zero-shot speech synthesis",
        "experimental": True,
        "requires_checkpoint": True,
        "checkpoint_env_var": F5TTSEngine.checkpoint_env_var,
    },
    "fish-speech": {
        "factory": FishSpeechEngine,
        "display_name": "Fish-Speech",
        "description": "High quality open-source speech model",
        "experimental": True,
        "requires_checkpoint": True,
        "checkpoint_env_var": FishSpeechEngine.checkpoint_env_var,
    },
}


def build_engine(name: str, config: Dict | None = None) -> BaseVoiceEngine:
    config = config or {}
    engine_name = (name or "").strip().lower().replace("_", "-")
    if engine_name == "":
        engine_name = "pyttsx3"

    descriptor = ENGINE_CAPABILITIES.get(engine_name)
    if descriptor is None:
        raise ValueError(f"Unsupported engine: {name}")

    factory = descriptor["factory"]
    if not factory.is_available():
        raise ValueError(f"Engine '{engine_name}' is currently unavailable.")

    if engine_name == "pyttsx3":
        return Pyttsx3Engine(
            voice_name=config.get("voice_name"),
            rate=int(config.get("rate", 170)),
            volume=float(config.get("volume", 0.9)),
        )
    return factory(**config)


def list_engines() -> List[Dict[str, object]]:
    return [
        {
            "name": key,
            "available": bool(info["factory"].is_available()),
            "experimental": bool(info.get("experimental")),
            "requires_checkpoint": bool(info.get("requires_checkpoint")),
            "checkpoint_env_var": info.get("checkpoint_env_var"),
            "display_name": info["display_name"],
            "description": info["description"],
        }
        for key, info in sorted(ENGINE_CAPABILITIES.items(), key=lambda kv: kv[0])
    ]
