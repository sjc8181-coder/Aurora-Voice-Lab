# Studio architecture

## Process boundaries

`AuroraVoiceLab.exe` is a PyInstaller one-file bootstrap containing Tk control UI, uv and a source/web payload. It installs managed CPython 3.12 plus two isolated, version-locked virtual environments. A per-installation OS file lock prevents concurrent bootstrap writes. Cancellation terminates the active bootstrap subprocess. The local uvicorn server binds only to 127.0.0.1 and identifies the installation in its health response.

React 19 / TypeScript is compiled by esbuild with no runtime CDN. FastAPI validates all requests, enforces local Host and same Origin, requires a random session header on mutations, and applies a strict CSP. No remote URL ingestion or arbitrary checkpoint path API is exposed. UUID-only artifact paths prevent traversal. This boundary does not protect against malicious software already executing as the same OS user.

SQLite WAL persists media, voice permissions, datasets, training, jobs and results. The queue allows eight pending/running jobs and serializes GPU work. Startup recovers queued/running jobs as interrupted. Main TTS, ASR, and conversion/training use isolated child processes so Windows releases CPU commit and CUDA allocations at child exit. Errors suppress raw third-party tracebacks in server logs. Audio and prompt content remain in local data/provenance records.

## Pipelines

- Ingestion: bounded stream -> signature check -> restricted-protocol ffmpeg -> 24 kHz mono analysis + 48 kHz stereo 24-bit intermediate -> energy segmentation, clipping/RMS/waveform -> SQLite.
- Voice profile: explicit rights and single-speaker confirmation -> 3-30 second reference -> SHA-256, lineage/version, optional expiry/training permission.
- TTS: normalized Korean text -> bounded sentence chunks -> pinned Qwen3-TTS Base or CustomVoice -> optional speed/pitch/gain DSP -> measured WAV/FLAC24 + provenance JSON. Base cloning and 1.7B CustomVoice instruction control are distinct modes.
- Analysis: faster-whisper-small transcription, YIN pitch statistics, optional Resemblyzer embeddings and clustering. This is diarization of non-overlapping segments, not separation of overlapping speakers.
- Conversion: pinned Seed-VC with CAMPPlus/Whisper/BigVGAN, plus RMVPE for singing. Cover mode uses Demucs stems before conversion and stereo remix afterwards.
- Training: selected speaker -> segments <=8 s -> signal-health threshold and byte-identical deduplication -> held-out segment -> Seed-VC parameter updates -> full optimizer/scheduler/RNG/data-order checkpoint and smaller inference weights. Resume validates dataset/mode and restores saved state. Not TTS fine-tuning.
- Evaluation: measured time/RTF/allocated GPU peak where instrumented, internal speaker cosine for clones, independent ASR CER/WER on demand. No fabricated MOS or SNR.

## Main source map

`packages/aurora_studio/app.py`: schemas/routes/security. `service.py`: media/profile/TTS orchestration. `models.py`: pinned download/hash verification and Qwen inference. `extensions.py`: conversion/dataset/training orchestration. `audio.py`: decoding/DSP/signal measures. `jobs.py`: cancellation/lifecycle. `store.py`: SQLite repository. `scripts/extension_worker.py`: pinned adapter integration. `scripts/seed_training.py`: actual parameter training/checkpoints. `scripts/desktop_launcher.py`: executable lifecycle. `scripts/build_desktop.py`: distributable assembly. `apps/web/src`: authored UI.

Legacy workspace packages are not mounted, bundled, or used by this executable. Research features not implemented are listed in README instead of exposed as successful placeholders. Model and dependency pins are reproducibility inputs, not guarantees that upstream artifacts remain available forever.
