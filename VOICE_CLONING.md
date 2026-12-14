# Voice cloning

Choose a 3-30 second single-speaker reference without music, clipping, reverberation or overlapping voices. Exact reference text is optional; do not invent a transcript. Register explicit voice rights, then choose the registered voice and Qwen Base in the studio. Reference conditioning is immediate and does not update model parameters.

Profiles preserve source/reference hashes, version lineage, creation/consent times, rights notes, expiry, commercial-use and training-use metadata. Current UI exposes a basic registration/revocation flow; the local API also supports profile version lineage and expiry fields. This is a local consent record, not independent verification of the speaker or a legal-rights certification.

Exports contain a sidecar JSON with controls, model, voice profile, seed and output hash. This is provenance metadata, not an inaudible watermark. Internal speaker-encoder cosine is not an independent similarity score or biometric identity guarantee. The supplied sample references are themselves synthetic; generalization to an actual person's voice needs consented data and listening evaluation.
