from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    model_dir: Path
    web_dir: Path
    max_upload_bytes: int = 250 * 1024 * 1024
    max_audio_seconds: int = 1800

    @classmethod
    def default(cls) -> "Settings":
        root = Path(__file__).resolve().parents[2]
        return cls(
            Path(os.environ.get("AURORA_DATA_DIR", root / "data")).resolve(),
            Path(os.environ.get("AURORA_MODEL_DIR", root / "models")).resolve(),
            root / "apps" / "web" / "dist",
        )

    def prepare(self) -> None:
        for path in (self.data_dir, self.model_dir, self.data_dir / "media", self.data_dir / "logs"):
            path.mkdir(parents=True, exist_ok=True)

    @property
    def database(self) -> Path:
        return self.data_dir / "studio.sqlite3"


MODELS = {
    "qwen-base": {
        "name": "Qwen3-TTS 0.6B / Voice Clone",
        "repo": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "revision": "5d83992436eae1d760afd27aff78a71d676296fc",
        "kind": "clone",
        "license": "Apache-2.0",
        "languages": ["ko", "en", "ja", "zh"],
        "emotion_control": False,
    },
    "qwen-custom": {
        "name": "Qwen3-TTS 0.6B / Studio Voices",
        "repo": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "revision": "85e237c12c027371202489a0ec509ded67b5e4b5",
        "kind": "preset",
        "license": "Apache-2.0",
        "languages": ["ko", "en", "ja", "zh"],
        "emotion_control": False,
    },
}

LANGUAGES = {"ko": "Korean", "en": "English", "ja": "Japanese", "zh": "Chinese"}
SPEAKERS = {"ko": "Sohee", "en": "Ryan", "ja": "Ono_Anna", "zh": "Vivian"}

MODELS["qwen-base-hq"] = {**MODELS["qwen-base"], "name": "Qwen3-TTS 1.7B / Studio Clone",
    "repo": "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "revision": "fd4b254389122332181a7c3db7f27e918eec64e3"}
MODELS["qwen-custom-hq"] = {**MODELS["qwen-custom"], "name": "Qwen3-TTS 1.7B / Expressive Voices",
    "repo": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "revision": "0c0e3051f131929182e2c023b9537f8b1c68adfe",
    "emotion_control": True}
