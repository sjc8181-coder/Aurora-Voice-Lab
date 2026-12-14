# Models and provenance

Qwen models use pinned Hugging Face commits and safetensors, SDPA and BF16 on CUDA. Downloads verify available LFS SHA-256 metadata and write a local manifest. `모델 관리 > 파일 검증` recomputes file hashes. 0.6B Base is the clone engine; 0.6B CustomVoice is the preset engine. 1.7B variants are optional, not part of the measured 8 GB run. Style instructions are enabled only for 1.7B CustomVoice.

Exact Qwen revisions are in `packages/aurora_studio/config.py`; extension repository revisions are in `configs/model-revisions.json`. Seed-VC source is pinned to `51383efd921027683c89e5348211d93ff12ac2a8`. Large legacy `.pth` checkpoints are obtained only from configured repositories, not arbitrary user-uploaded Python pickle files. Default Qwen inference uses local-only loading after installation. Extension downloads may contact official hosts to retrieve missing models.

Sources: [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS), [0.6B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base), [Seed-VC](https://github.com/Plachtaa/seed-vc), [PyTorch CUDA installation](https://pytorch.org/get-started/locally/).

Do not infer commercial voice/content rights from an open model license. Review `LICENSES.md` and the original model cards before distribution.
