from __future__ import annotations

from pathlib import Path


def is_experimental_engine_enabled() -> bool:
    from os import getenv

    return getenv("AURORA_EXPERIMENTAL_TTS", "0").strip().lower() in {"1", "true", "yes", "on"}


def is_checkpoint_available(env_var_name: str) -> bool:
    from os import getenv

    path = getenv(env_var_name, "").strip()
    if not path:
        return False
    return Path(path).expanduser().exists()
