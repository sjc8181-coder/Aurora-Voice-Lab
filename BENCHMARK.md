# Measured validation and limits

Environment: Windows 11 Pro, RTX 4060 8 GB, RAM 16 GB, torch 2.8.0+cu128, Python 3.12, qwen-tts 0.1.1. Source input is locally generated synthetic speech, not a real person's private recording. Runtime reports are included separately in the release verification folder.

| Qwen 0.6B case | Audio seconds | Inference seconds | Inference RTF | Allocated GPU peak GB |
|---|---:|---:|---:|---:|
| Korean preset | 14.58 | 52.676 | 3.613 | 2.144 |
| Reference clone | 4.97 | 15.770 | 3.173 | 2.410 |
| Reload regression | 4.64 | 14.219 | 3.064 | 2.452 |

RTF above one means slower than real time. These are measured per-job examples, not guaranteed speed. Model-load time is separate. GPU peak refers to PyTorch allocated memory, not all driver/process/OS memory. Clone internal speaker cosine was about 0.986 and 0.991; this self-reference test does not establish human resemblance.

Independent Whisper-small ASR returned CER 0 and WER 0 on three Korean sentences. Normalization is NFC/lowercase with punctuation removed and spaces excluded for CER. This tiny sample is not a broad accuracy evaluation; ASR itself can make mistakes. No human MOS was measured.

Actual Seed voice and singing inference, Demucs cover processing, ten-minute input processing, three total training steps with stateful resume, held-out checkpoint inference, and synthetic two-speaker MP4 diarization have execution reports. The earlier cover smoke input was speech, not a natural singer; interpret it as path execution only. Consult the final verification report for later fixture checks and final unit/EXE results.

Reproduce from a configured checkout with `python -m pytest tests/test_studio.py tests/test_release.py`, `node node_modules/typescript/bin/tsc --noEmit`, and `node build.mjs` in the web directory. Neural scripts in `scripts` perform actual GPU work and may download pinned models. `neural_smoke.py`, `extension_smoke.py`, `acceptance_training.py`, `acceptance_diarization.py`, `acceptance_asr.py` record file-based evidence. Never reinterpret passing infrastructure checks as an assertion that all requested research capabilities are complete.
