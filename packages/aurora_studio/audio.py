from __future__ import annotations

import hashlib
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".mp4", ".mov", ".mkv", ".webm", ".avi"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sniff_media(path: Path) -> None:
    if path.suffix.lower() not in EXTENSIONS:
        raise ValueError("Unsupported media extension.")
    with path.open("rb") as stream:
        header = stream.read(64)
    accepted = (
        (header[:4] in {b"RIFF", b"RF64"} and header[8:12] in {b"WAVE", b"AVI "})
        or header.startswith((b"fLaC", b"OggS", b"ID3", b"\x1a\x45\xdf\xa3"))
        or header[4:8] in {b"ftyp", b"moov", b"mdat", b"wide"}
        or (len(header) >= 2 and header[0] == 255 and header[1] & 0xE0 == 0xE0)
    )
    if not accepted:
        raise ValueError("The file contents are not a supported audio/video container.")


def ffmpeg() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def normalize(source: Path, destination: Path, max_seconds: int = 1800, sample_rate: int = 24000, channels: int = 1) -> None:
    sniff_media(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [ffmpeg(), "-nostdin", "-hide_banner", "-v", "error", "-y", "-protocol_whitelist", "file,pipe",
               "-i", str(source), "-map", "0:a:0", "-t", str(max_seconds + 1), "-vn", "-ac", str(channels), "-ar", str(sample_rate),
               "-c:a", "pcm_s24le" if channels > 1 else "pcm_s16le", str(destination)]
    try:
        proc = subprocess.run(command, capture_output=True, timeout=240,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if proc.returncode:
            raise ValueError("Unable to decode audio. The media may be damaged or contain no audio track.")
        info = sf.info(destination)
        if info.duration < 0.25 or info.duration > max_seconds:
            raise ValueError(f"Audio duration must be between 0.25 and {max_seconds} seconds.")
    except Exception:
        destination.unlink(missing_ok=True)
        raise


def analyze(path: Path) -> dict[str, Any]:
    samples, sr = sf.read(path, dtype="float32", always_2d=True)
    x = samples.mean(axis=1)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("The audio is empty or contains invalid samples.")
    duration = len(x) / sr
    frame_size = max(1, int(sr * 0.02))
    padded = np.pad(x, (0, (-len(x)) % frame_size))
    rms = np.sqrt(np.mean(padded.reshape(-1, frame_size) ** 2, axis=1))
    rms_db = 20 * np.log10(np.maximum(rms, 1e-7))
    threshold = max(-50.0, float(np.percentile(rms_db, 90)) - 30.0)
    active = rms_db > threshold
    silent_ratio = float(1 - np.mean(active))
    clipping = float(np.mean(np.abs(x) >= 0.995))
    overall_db = float(20 * np.log10(max(float(np.sqrt(np.mean(x * x))), 1e-7)))
    noise_floor = float(np.percentile(rms_db, 10))
    # This is a signal-health heuristic, not MOS, true SNR, or speaker similarity.
    dynamic_proxy = max(0.0, float(np.percentile(rms_db, 90)) - noise_floor)
    score = 100 - min(65, clipping * 1000) - min(40, silent_ratio * 45)
    if overall_db < -45:
        score = min(score, 15)
    if duration < 3:
        score -= 25
    warnings = []
    if clipping > 0.001:
        warnings.append("clipping")
    if silent_ratio > 0.65:
        warnings.append("excessive_silence")
    if overall_db < -38:
        warnings.append("low_level")
    if duration < 3:
        warnings.append("too_short_for_clone")
    envelope = np.array_split(x, min(600, len(x)))
    waveform = [[round(float(np.min(a)), 5), round(float(np.max(a)), 5)] for a in envelope]
    segments = []
    start = None
    last_active = 0
    for index, voiced in enumerate(active):
        if voiced:
            if start is None:
                start = max(0, index - 5)
            last_active = index
        if start is not None and (index - last_active >= 25 or index - start >= 1200 or index == len(active) - 1):
            end = min(len(active), last_active + 8)
            if (end - start) * 0.02 >= 1:
                segments.append({"start": round(start * 0.02, 2), "end": round(min(duration, end * 0.02), 2)})
            start = None
    if not segments and np.any(active):
        segments = [{"start": 0, "end": round(min(duration, 24), 2)}]
    longest = max(segments, key=lambda row: row["end"] - row["start"], default={"start": 0, "end": min(duration, 15)})
    reference = {"start": longest["start"], "end": min(longest["end"], longest["start"] + 24)}
    return {"duration": round(duration, 3), "sample_rate": sr, "channels": samples.shape[1],
            "signal_score": round(max(0, min(100, score)), 1), "rms_dbfs": round(overall_db, 2),
            "peak_dbfs": round(20 * math.log10(max(float(np.max(np.abs(x))), 1e-7)), 2),
            "clipping_ratio": round(clipping, 6), "silence_ratio": round(silent_ratio, 4),
            "dynamic_range_proxy_db": round(dynamic_proxy, 2), "warnings": warnings,
            "waveform": waveform, "segments": segments[:300], "suggested_reference": reference,
            "analysis_method": "20ms energy segmentation; not speaker diarization or perceptual quality"}


def extract_reference(source: Path, destination: Path, start: float, end: float) -> dict[str, Any]:
    info = sf.info(source)
    if start < 0 or end > info.duration + 0.01 or not 3 <= end - start <= 30:
        raise ValueError("Choose one speaker's continuous 3-30 second reference within the audio duration.")
    with sf.SoundFile(source) as stream:
        stream.seek(round(start * info.samplerate))
        x = stream.read(round((end - start) * info.samplerate), dtype="float32", always_2d=True).mean(axis=1)
    if np.sqrt(np.mean(x * x)) < 0.001:
        raise ValueError("This reference is nearly silent. Choose an audible speech segment.")
    sf.write(destination, x, info.samplerate, subtype="PCM_16")
    return analyze(destination)


def process_audio(x: np.ndarray, sr: int, speed: float = 1, pitch: float = 0, gain_db: float = 0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if not np.isfinite(x).all() or x.size == 0:
        raise ValueError("The model produced invalid audio. Please retry.")
    if pitch or speed != 1:
        import librosa
        if pitch:
            x = librosa.effects.pitch_shift(x, sr=sr, n_steps=pitch)
        if speed != 1:
            x = librosa.effects.time_stretch(x, rate=speed)
    x *= 10 ** (gain_db / 20)
    peak = float(np.max(np.abs(x)))
    if peak > 0.98:
        x *= 0.98 / peak
    fade = min(len(x) // 2, round(sr * 0.005))
    if fade:
        x[:fade] *= np.linspace(0, 1, fade)
        x[-fade:] *= np.linspace(1, 0, fade)
    return x.astype(np.float32)


def master_vocal(x: np.ndarray, sr: int) -> np.ndarray:
    # Gentle high-pass and soft compression. No claimed restoration of lost information.
    x = sosfilt(butter(2, 65, "highpass", fs=sr, output="sos"), x, axis=0)
    return (np.tanh(x * 1.35) / 1.35).astype(np.float32)
