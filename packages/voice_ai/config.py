"""Global configuration and workspace paths."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict


def _find_project_root(start: Path | None = None) -> Path:
    current = (start or Path(__file__).resolve()).parent
    for _ in range(12):
        if (current / "pyproject.toml").exists() and (current / "apps").exists():
            return current
        if current.parent == current:
            break
        current = current.parent
    raise RuntimeError("AURORA project root not found from current path: " + str((start or Path(__file__).resolve()).parent))


@dataclass(frozen=True)
class AuroraPaths:
    project_root: Path
    outputs_dir: Path
    voice_dir: Path
    manifest_dir: Path
    raw_dir: Path
    profile_dir: Path
    tts_dir: Path
    config_path: Path

    @classmethod
    def default(cls) -> "AuroraPaths":
        root = _find_project_root()
        outputs = root / "outputs"
        return cls(
            project_root=root,
            outputs_dir=outputs,
            voice_dir=outputs / "voices",
            manifest_dir=outputs / "manifests",
            raw_dir=outputs / "raw",
            profile_dir=outputs / "profiles",
            tts_dir=outputs / "tts",
            config_path=root / "configs" / "defaults.json",
        )

    def ensure_dirs(self) -> "AuroraPaths":
        for path in [
            self.outputs_dir,
            self.voice_dir,
            self.manifest_dir,
            self.raw_dir,
            self.profile_dir,
            self.tts_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)
        return self


def load_config() -> Dict[str, Any]:
    paths = AuroraPaths.default()
    if not paths.config_path.exists():
        return {}
    with paths.config_path.open("r", encoding="utf-8") as fp:
        return json.loads(fp.read())
