from __future__ import annotations

import gc
import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from .audio import sha256
from .config import LANGUAGES, MODELS, SPEAKERS, Settings
from .jobs import JobContext
from .resources import require_space
from .device import select_device, record_device


class ModelManager:
    """Pinned weights, verified downloads, and a single resident GPU model."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model: Any = None
        self.loaded_id: str | None = None
        self.prompts: dict[tuple[str, str], Any] = {}
        self.device = "unloaded"

    def directory(self, model_id: str) -> Path:
        if model_id not in MODELS:
            raise ValueError("Unknown model.")
        return self.settings.model_dir / model_id

    def manifest(self, model_id: str) -> dict[str, Any] | None:
        try:
            info = json.loads((self.directory(model_id) / "installed.json").read_text(encoding="utf-8"))
            if info["revision"] != MODELS[model_id]["revision"]:
                return None
            if not info.get("files"):
                return None
            for name, row in info["files"].items():
                path = (self.directory(model_id) / name).resolve()
                if not path.is_relative_to(self.directory(model_id).resolve()) or path.stat().st_size != row["size"]:
                    return None
            return info
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def list(self) -> list[dict[str, Any]]:
        return [{"id": identifier, **spec, "installed": bool(self.manifest(identifier)),
                 "loaded": identifier == self.loaded_id, "runtime_installed": importlib.util.find_spec("qwen_tts") is not None,
                 "requires_download": True} for identifier, spec in MODELS.items()]

    def install(self, model_id: str, ctx: JobContext) -> dict[str, Any]:
        from huggingface_hub import HfApi, snapshot_download
        directory = self.directory(model_id)
        spec = MODELS[model_id]
        ctx.progress(2, "downloading_model")
        directory.mkdir(parents=True, exist_ok=True)
        metadata = HfApi(token=False).model_info(spec['repo'], revision=spec['revision'], files_metadata=True)
        missing_bytes = sum(remote.size or 0 for remote in metadata.siblings
            if Path(remote.rfilename).suffix in {'.json','.txt','.safetensors','.md'}
            and (not (directory/remote.rfilename).is_file()
                 or (directory/remote.rfilename).stat().st_size != (remote.size or 0)))
        require_space(directory, missing_bytes, reserve_bytes=512*1024**2)
        # Only tensor weights and data/configuration are downloaded, not executable remote code.
        snapshot_download(repo_id=spec["repo"], revision=spec["revision"], local_dir=directory,
                          allow_patterns=["*.json", "*.txt", "*.safetensors", "README.md"],
                          max_workers=2, token=False)
        ctx.progress(80, "verifying_model")
        files = {}
        for remote in metadata.siblings:
            ctx.check()
            path = directory / remote.rfilename
            if not path.is_file():
                continue
            digest = sha256(path)
            if remote.lfs and digest != remote.lfs.sha256:
                raise ValueError("Model checksum does not match the publisher. Reinstall this model.")
            files[remote.rfilename] = {"sha256": digest, "size": path.stat().st_size,
                                      "publisher_sha256_verified": bool(remote.lfs)}
        if "model.safetensors" not in files or "speech_tokenizer/model.safetensors" not in files:
            raise ValueError("The download is incomplete. Retry model installation.")
        manifest = {"repo": spec["repo"], "revision": spec["revision"], "license": spec["license"], "files": files}
        temp = directory / "installed.json.tmp"
        temp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        temp.replace(directory / "installed.json")
        return {"model_id": model_id, "installed": True, "verified_files": len(files)}

    def verify(self, model_id: str, ctx: JobContext) -> dict[str, Any]:
        manifest = self.manifest(model_id)
        if not manifest:
            raise ValueError("Install this model first.")
        for index, (name, item) in enumerate(manifest["files"].items()):
            ctx.progress(int(index / len(manifest["files"]) * 99), "verifying_model")
            if sha256(self.directory(model_id) / name) != item["sha256"]:
                raise ValueError("Model checksum failed. Reinstall this model before using it.")
        return {"model_id": model_id, "verified": True}

    def unload(self) -> dict[str, Any]:
        self.prompts.clear()
        self.model = None
        self.loaded_id = None
        self.device = "unloaded"
        gc.collect()
        import sys
        if "torch" in sys.modules:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return {"unloaded": True}

    def load(self, model_id: str, ctx: JobContext) -> float:
        if self.loaded_id == model_id and self.model is not None:
            return 0
        if not self.manifest(model_id):
            raise ValueError("Install the selected model in Model Manager first.")
        self.unload()
        ctx.progress(5, "loading_model")
        started = time.perf_counter()
        # All inference is local. Explicit installs above are the only network model operations.
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["DO_NOT_TRACK"] = "1"
        import torch
        from qwen_tts import Qwen3TTSModel
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.device = select_device(self.settings.data_dir)
        record_device(ctx.store, ctx.id, self.device, 'tts')
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.model = Qwen3TTSModel.from_pretrained(str(self.directory(model_id)), device_map=self.device,
                                                dtype=dtype, attn_implementation="sdpa", local_files_only=True,
                                                low_cpu_mem_usage=True)
        self.loaded_id = model_id
        return time.perf_counter() - started

    def prepare_voice(self, voice: dict[str, Any], reference: Path, ctx: JobContext) -> Any:
        key = (voice["id"], voice["provenance_hash"])
        if key not in self.prompts:
            ctx.progress(12, "encoding_voice")
            if len(self.prompts) >= 8:
                self.prompts.pop(next(iter(self.prompts)))
            self.prompts[key] = self.model.create_voice_clone_prompt(
                ref_audio=str(reference), ref_text=voice.get("transcript") or None,
                x_vector_only_mode=not bool(voice.get("transcript")))
        return self.prompts[key]

    def generate_segment(self, text: str, language: str, prompt: Any, instruction: str,
                         seed: int, ctx: JobContext) -> tuple[np.ndarray, int]:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        class StopOnCancel(StoppingCriteria):
            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                return ctx.event.is_set()

        torch.manual_seed(seed)
        if self.device.startswith("cuda"):
            torch.cuda.manual_seed_all(seed)
        options = {"max_new_tokens": 900, "do_sample": True, "temperature": 0.7, "top_p": 0.9,
                   "repetition_penalty": 1.05, "stopping_criteria": StoppingCriteriaList([StopOnCancel()])}
        with torch.inference_mode():
            if prompt is None:
                kwargs = {"text": text, "language": LANGUAGES[language], "speaker": SPEAKERS[language], **options}
                if instruction and MODELS[self.loaded_id]["emotion_control"]:
                    kwargs["instruct"] = instruction
                waves, sr = self.model.generate_custom_voice(**kwargs)
            else:
                waves, sr = self.model.generate_voice_clone(text=text, language=LANGUAGES[language],
                                                          voice_clone_prompt=prompt, **options)
        ctx.check()
        return np.asarray(waves[0], dtype=np.float32), int(sr)

    def speaker_similarity(self, prompt: Any, audio: np.ndarray, sr: int) -> float | None:
        if prompt is None:
            return None
        import torch
        with torch.inference_mode():
            generated = self.model.create_voice_clone_prompt(ref_audio=(audio[:sr * 30], sr), x_vector_only_mode=True)
            value = torch.nn.functional.cosine_similarity(prompt[0].ref_spk_embedding.float().reshape(1, -1),
                                                         generated[0].ref_spk_embedding.float().reshape(1, -1)).item()
        return round(float(value), 4)
