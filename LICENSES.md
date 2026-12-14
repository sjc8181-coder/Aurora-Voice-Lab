# Third-party notices

Aurora's new application glue is distributed under GPL-3.0-or-later in this source release. Upstream code retains its own copyright and license. The complete included Seed-VC source and its GNU GPL v3 text are provided, along with corresponding Aurora source and build scripts. Generated audio is not automatically licensed by a model's code license; voice, training data and source recording rights remain separate.

| Component | Upstream license / notice |
|---|---|
| Qwen3-TTS code and selected model cards | Apache-2.0 |
| Seed-VC code / selected model card | GPL-3.0 |
| PyTorch / torchaudio | BSD-style; bundled third-party notices apply |
| Demucs, Whisper, faster-whisper, Resemblyzer | MIT, retain upstream notices |
| BigVGAN, OpenVoice, RMVPE repository assets | Review individual model/source licenses and retained notices |
| CAMPPlus / FunASR | Apache-2.0 according to pinned repository metadata |
| React / esbuild / uv | MIT / MIT / MIT-or-Apache-2.0 respectively |
| CPython / Tcl-Tk | Python and Tcl/Tk distribution licenses |
| PyInstaller | GPL with its bootloader distribution exception; upstream license text included |
| FFmpeg / imageio-ffmpeg | FFmpeg build-specific LGPL/GPL and external-library notices apply |
| NVIDIA CUDA runtime | NVIDIA package EULAs retained in installed distributions |

Full installed wheel license texts, available metadata and source links are collected under `docs/licenses`. `third_party/seed-vc/LICENSE` is preserved without modification. Dependency lockfiles enumerate exact application runtime package versions. The lightweight Windows ZIP contains a bootstrap rather than redistributing all downloaded CUDA/model binaries; prepared local runtime directories retain their package license files.

Primary references: [Seed-VC license](https://github.com/Plachtaa/seed-vc/blob/51383efd921027683c89e5348211d93ff12ac2a8/LICENSE), [Qwen license](https://github.com/QwenLM/Qwen3-TTS/blob/main/LICENSE), [uv licensing](https://github.com/astral-sh/uv/blob/main/LICENSE-APACHE). This notice is not a legal certification or assurance that arbitrary redistribution/commercial voice use is authorized. Review the actual licenses and model cards for the intended use.
