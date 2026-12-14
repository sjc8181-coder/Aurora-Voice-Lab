"""Audio media helpers."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Iterable


AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
SUPPORTED_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS


def is_audio_file(path: Path) -> bool:
    return path.suffix.lower() in AUDIO_EXTENSIONS


def is_video_file(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTENSIONS


def is_supported_file(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def _run(cmd: Iterable[str]) -> None:
    proc = subprocess.run(list(cmd), check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "ffmpeg command failed.\n"
            f"cmd={cmd}\n"
            f"stdout={proc.stdout}\n"
            f"stderr={proc.stderr}"
        )


def require_ffmpeg(ffmpeg_binary: str = "ffmpeg") -> None:
    if shutil.which(ffmpeg_binary) is None:
        raise RuntimeError(
            "ffmpeg not found. Install with `winget install --id Gyan.FFmpeg -e` "
            "(or add AURORA_FFMPEG_BINARY to a full executable path), "
            "before processing non-wav files and video files."
        )


def normalize_to_wav16k_mono(source: Path, target: Path, ffmpeg_binary: str = "ffmpeg") -> Path:
    """Convert any supported media to WAV mono 16 kHz PCM."""
    require_ffmpeg(ffmpeg_binary)
    target.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_binary,
        "-y",
        "-i",
        str(source),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-acodec",
        "pcm_s16le",
        str(target),
    ]
    _run(cmd)
    return target
