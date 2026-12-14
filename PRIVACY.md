# Local processing and privacy

The API listens on loopback only. Audio inference, conversion, ASR and training run on this computer. No cloud synthesis endpoint, remote upload connector, account login, analytics UI or URL downloader is exposed. Package/model retrieval contacts PyPI, Python/uv distribution servers, GitHub, Hugging Face, PyTorch and model-author hosts. Those hosts see download requests and network metadata, not intentionally uploaded audio.

Telemetry environment flags are disabled for integrated model tooling. This is not a network isolation guarantee against unrelated software or all future upstream changes. After installing required models, the tested Qwen synthesis path runs with Hugging Face/Transformers offline flags. The portable ZIP needs internet for first setup; optional capabilities may download missing models later.

All media, transcripts, rights notes, embeddings/checkpoints and provenance remain ordinary local files. Job records and JSON exports can contain full text and paths. Application logs avoid prompt text and raw model tracebacks, but installation logs can contain local paths and network errors. Data is not encrypted; secure erasure, role-based multi-user isolation and regulatory compliance certification are not provided.

Only use voices and source media you have rights to use. Revocation/expiry block new profile use but do not erase existing outputs/checkpoints. Do not use outputs for deception, impersonation without permission or authentication bypass. Generated output includes synthetic/provenance metadata in a separate JSON file; no robust audio watermark is claimed.
