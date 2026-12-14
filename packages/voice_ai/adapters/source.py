"""Input source adapters."""

from __future__ import annotations

import hashlib
import os
import shutil
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from voice_ai.audio.media import is_audio_file, is_video_file


@dataclass
class SourceAsset:
    source_type: str
    source_path: Path
    source_uri: str
    original_name: str


class SourceAdapter(ABC):
    source_type: str

    @abstractmethod
    def fetch(self, source_uri: str, workspace_dir: Path) -> SourceAsset:
        raise NotImplementedError


class LocalAudioAdapter(SourceAdapter):
    source_type = "local_audio"

    def fetch(self, source_uri: str, workspace_dir: Path) -> SourceAsset:
        path = Path(source_uri).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Audio source not found: {path}")
        if not is_audio_file(path):
            raise ValueError(f"Unsupported local audio extension: {path.suffix}")
        filename = f"upload_{hashlib.sha256(source_uri.encode()).hexdigest()}{path.suffix.lower()}"
        dst = workspace_dir / filename
        shutil.copy2(path, dst)
        return SourceAsset(self.source_type, dst, str(path), path.name)


class LocalVideoAdapter(SourceAdapter):
    source_type = "local_video"

    def fetch(self, source_uri: str, workspace_dir: Path) -> SourceAsset:
        path = Path(source_uri).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Video source not found: {path}")
        if not is_video_file(path):
            raise ValueError(f"Unsupported local video extension: {path.suffix}")
        filename = f"video_{hashlib.sha256(source_uri.encode()).hexdigest()}{path.suffix.lower()}"
        dst = workspace_dir / filename
        shutil.copy2(path, dst)
        return SourceAsset(self.source_type, dst, str(path), path.name)


class DirectURLAdapter(SourceAdapter):
    source_type = "url"

    def fetch(self, source_uri: str, workspace_dir: Path) -> SourceAsset:
        parsed = urllib.parse.urlparse(source_uri)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError("URL adapter accepts only http/https")
        ext = Path(parsed.path).suffix.lower() or ".bin"
        if ext not in {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".mp4", ".mov", ".mkv", ".webm", ".avi"}:
            raise ValueError("Unsupported URL file extension")
        filename = f"url_{hashlib.sha256(source_uri.encode()).hexdigest()}{ext}"
        dst = workspace_dir / filename
        with urllib.request.urlopen(source_uri) as response, dst.open("wb") as fp:
            shutil.copyfileobj(response, fp)
        return SourceAsset(self.source_type, dst, source_uri, Path(parsed.path).name or filename)


def get_adapter(source_type: str) -> SourceAdapter:
    if source_type == LocalAudioAdapter.source_type:
        return LocalAudioAdapter()
    if source_type == LocalVideoAdapter.source_type:
        return LocalVideoAdapter()
    if source_type == DirectURLAdapter.source_type:
        return DirectURLAdapter()
    raise ValueError(f"Unsupported source_type: {source_type}")
