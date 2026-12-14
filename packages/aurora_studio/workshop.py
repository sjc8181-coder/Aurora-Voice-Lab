"""Project-first access to saved weights, incremental training and audible results."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from .projects import Projects
from .store import utcnow, valid_id


class WorkshopTestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    training_id: str
    kind: Literal["text", "speech", "song"] = "text"
    text: str = Field(default="안녕하세요. 학습한 목소리를 지금 들어 보고 있습니다.", min_length=1, max_length=1000)
    media_id: str | None = None
    steps: int = Field(default=25, ge=4, le=100)
    key: int = Field(default=0, ge=-12, le=12)
    similarity: float = Field(default=0.7, ge=0.0, le=1.0)
    vocal_db: float = Field(default=0.0, ge=-24, le=12)
    instrumental_db: float = Field(default=0.0, ge=-24, le=12)


class WorkshopContinueRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    training_id: str
    additional_steps: int = Field(default=500, ge=1, le=20000)
    augment: bool = False


class VoiceWorkshop(Projects):
    FILES = {"model": "voice-model.pth", "resume": "checkpoint.pth", "config": "config.yaml",
             "manifest": "dataset_manifest.json", "metrics": "metrics.json"}

    def __init__(self, studio, extensions):
        super().__init__(studio, extensions)
        self._studio, self._ext = studio, extensions
        # Before projects existed, runs belonged only to a voice. There is one
        # project per voice; preserve the run and its identity, not a duplicate.
        by_voice = {p["voice_id"]: p["id"] for p in self.store.list("projects", limit=10000)}
        for run in self.store.list("training", limit=10000):
            if not run.get("project_id") and run.get("voice_id") in by_voice:
                self.store.update("training", run["id"], **{
                    "project_id": by_voice[run["voice_id"]], "legacy_project_link": True,
                })

    def saved_run(self, identifier: str, run_id: str) -> dict:
        self.authorized(identifier)
        run = self.store.get("training", valid_id(run_id))
        if not run or run.get("project_id") != identifier:
            raise ValueError("This learned model does not belong to the selected project.")
        if run.get("status") not in {"completed", "stopped", "interrupted"} or not run.get("step", 0):
            raise ValueError("Wait for a saved checkpoint or stop training before using this model.")
        for key in ("model", "config"):
            if not (self.data / "training" / run_id / self.FILES[key]).is_file():
                raise ValueError("Saved model/config is missing. The training record alone is not a usable model.")
        return run

    def summary(self, identifier: str) -> dict:
        result = super().summary(identifier)
        for run in result["runs"]:
            folder = self.data / "training" / valid_id(run["id"])
            run["files"] = [{"kind": kind, "name": name, "bytes": (folder / name).stat().st_size,
                             "url": f"/api/projects/{identifier}/training/{run['id']}/files/{kind}"}
                            for kind, name in self.FILES.items() if (folder / name).is_file()]
            present = {f["kind"] for f in run["files"]}
            run["usable"] = {"model", "config"}.issubset(present) and run.get("step", 0) > 0 and run.get("status") in {"completed", "stopped", "interrupted"}
            run["can_resume"] = run["usable"] and "resume" in present
            run["folder"] = str(folder)
        usable = [r for r in result["runs"] if r["usable"]]
        preferred = result.get("active_training_id")
        if preferred not in {r["id"] for r in usable}:
            preferred = usable[0]["id"] if usable else None
        result["active_training_id"] = preferred
        result["storage"] = {"data": str(self.data), "models": str(self._studio.settings.model_dir),
                             "exports": str(self.data / "exports")}
        return result

    def select(self, identifier: str, run_id: str) -> dict:
        self.saved_run(identifier, run_id)
        self.store.update("projects", identifier, **{"active_training_id": run_id, "updated_at": utcnow()})
        return {"active_training_id": run_id}

    def model_file(self, identifier: str, run_id: str, kind: str) -> Path:
        self.saved_run(identifier, run_id)
        if kind not in self.FILES:
            raise ValueError("Unknown model file.")
        path = (self.data / "training" / valid_id(run_id) / self.FILES[kind]).resolve()
        if not path.is_relative_to((self.data / "training").resolve()) or not path.is_file():
            raise ValueError("Model file is unavailable.")
        return path

    def _preview_after_training(self, identifier: str, result: dict, ctx) -> dict:
        run_id = result.get("id")
        if not run_id or result.get("status") not in {"completed", "stopped"}:
            return result
        self.store.update("projects", identifier, **{"active_training_id": run_id})
        try:
            self.compare(identifier, run_id, ctx)
        except Exception as exc:
            # A preview failure must never invalidate successfully saved weights.
            self.store.update("training", run_id, **{"preview_error": str(exc)[:500]})
        return self.store.get("training", run_id)

    def train(self, identifier: str, body: dict, ctx) -> dict:
        return self._preview_after_training(identifier, super().train(identifier, body, ctx), ctx)

    def continue_training(self, identifier: str, body: dict, ctx) -> dict:
        project, _ = self.authorized(identifier)
        run = self.saved_run(identifier, body["training_id"])
        extra = body["additional_steps"]
        controls = run.get("training_controls", {})
        common = {"name": project["name"], "mode": run["mode"], "seed": controls.get("seed", 42),
                  "learning_rate": controls.get("learning_rate", 1e-5), "save_every": 25,
                  "augment": body.get("augment", False)}
        unchanged = run.get("project_revision") == project.get("revision")
        if unchanged and (self.data / "training" / run["id"] / "checkpoint.pth").is_file():
            target = int(run.get("checkpoint_step", run["step"])) + extra
            if target > 20000:
                raise ValueError("The total step limit is 20000. Add fewer steps or start a new model version.")
            request = {**common, "dataset_id": run["dataset_id"], "steps": target,
                       "resume_id": run["id"], "warm_start_id": None}
            result = self._ext.train(request, ctx)
        else:
            # New data creates an independent version initialized from the chosen
            # learned weights. Original weights remain available for comparison.
            request = {**common, "steps": extra, "warm_start_id": run["id"]}
            result = super().train(identifier, request, ctx)
        return self._preview_after_training(identifier, result, ctx)

    def compare(self, identifier: str, run_id: str, ctx) -> dict:
        run = self.saved_run(identifier, run_id)
        dataset = self.store.get("datasets", run["dataset_id"])
        manifest_path = self.data / "datasets" / run["dataset_id"] / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if any(s.get("split") == "validation" for s in manifest.get("segments", [])):
                return super().compare(identifier, run_id, ctx)
        folder = self.data / "training" / run_id
        saved = json.loads((folder / "dataset_manifest.json").read_text(encoding="utf-8"))
        validation = saved.get("validation", [])
        source = run.get("validation_audio")
        if not source and validation:
            first = validation[0]
            source = first if isinstance(first, str) else first.get("path", first.get("audio"))
        if not source:
            raise ValueError("No held-out audio was saved. Use the text or audio test instead.")
        path = Path(source)
        if not path.is_absolute():
            path = self.data / "datasets" / run["dataset_id"] / path
        if not path.is_file() or not path.resolve().is_relative_to(self.data.resolve()):
            raise ValueError("Held-out audio is unavailable after migration.")
        voice = self._studio.get_voice_for_use(run["voice_id"])
        from .audio import sha256
        artifacts = []
        for role in ("baseline", "trained"):
            ctx.check()
            payload = {"source": str(path), "reference": str(self._studio.media_path(voice["reference_id"])),
                       "output": str(self.data / "jobs" / ctx.id / role), "singing": run["mode"] == "singing",
                       "steps": 12, "key": 0, "auto_key": False, "cfg": 0.7, "seed": 42,
                       "checkpoint": str(folder / "voice-model.pth") if role == "trained" else None,
                       "config": str(folder / "config.yaml"),
                       "baseline_config": str(folder / "config.yaml") if role == "baseline" else None}
            output = self._ext.run("convert", payload, ctx, vc=True)
            artifact = self._ext._register(Path(output["path"]), f"{dataset['name']} / {role}",
                                          "seed-vc-comparison", output.get("elapsed", 0), voice,
                                          {"project_id": identifier, "training_id": run_id,
                                           "comparison_role": role, "heldout_sha256": sha256(path),
                                           "device": output.get("device"), "gpu_peak_gb": output.get("gpu_peak_gb")})
            artifacts.append(artifact)
        comparison = {"baseline_id": artifacts[0]["id"], "trained_id": artifacts[1]["id"],
                      "quality_improved": None, "note": "학습 전후 같은 검증 음성입니다. 품질 향상 여부는 직접 비교해 주세요."}
        self.store.update("training", run_id, **{"comparison": comparison, "preview_error": None})
        return {"comparison": comparison, "artifacts": artifacts}

    def test(self, identifier: str, body: dict, ctx) -> dict:
        run = self.saved_run(identifier, body["training_id"])
        source_id = body.get("media_id")
        if body["kind"] == "text":
            ctx.progress(3, "generating_test_sentence")
            generated = self._studio.generate({"text": body["text"], "model_id": "qwen-custom",
                "voice_id": None, "speaker": "Sohee", "language": "ko", "speed": 1.0,
                "pitch": 0, "gain_db": 0, "pause_ms": 250, "instruction": "", "seed": 42,
                "normalize": True, "evaluate": False, "memory_safe": True}, ctx)
            source_id = generated["id"]
        if not source_id:
            raise ValueError("Upload or select a source audio file first.")
        self.store.get("media", valid_id(source_id))
        mode = "cover" if body["kind"] == "song" else run["mode"]
        request = {"media_id": source_id, "voice_id": run["voice_id"], "training_id": run["id"],
                   "mode": mode, "steps": body["steps"], "key": body["key"], "auto_key": False,
                   "similarity": body["similarity"], "vocal_db": body["vocal_db"],
                   "instrumental_db": body["instrumental_db"], "_model_mode": run["mode"]}
        if run["mode"] == "voice" and body["key"]:
            raise ValueError("This speech model has no pitch conditioning. Use key 0 or a singing model.")
        output = self._ext.convert(request, ctx)
        for artifact in output["artifacts"]:
            record = self.store.get("results", artifact["id"])
            provenance = {**record.get("provenance", {}), "project_id": identifier, "training_id": run["id"],
                          "workshop_kind": body["kind"], "source_media_id": source_id,
                          "learned_model_mode": run["mode"], "pitch_conditioned": run["mode"] == "singing"}
            self.store.update("results", artifact["id"], **{"provenance": provenance})
            artifact["provenance"] = provenance
        self.store.update("projects", identifier, **{"active_training_id": run["id"]})
        return {**output, "project_id": identifier, "training_id": run["id"], "source_media_id": source_id,
                "warning": "말소리 학습 모델을 사용했습니다. 가창 전용 모델보다 음정 보존이 제한됩니다."
                if mode == "cover" and run["mode"] == "voice" else None}


def install_routes(app, projects: VoiceWorkshop):
    @app.post("/api/projects/{identifier}/training/{run_id}/select")
    def select(identifier: str, run_id: str):
        return projects.select(identifier, run_id)

    @app.get("/api/projects/{identifier}/training/{run_id}/files/{kind}")
    def model_file(identifier: str, run_id: str, kind: str):
        path = projects.model_file(identifier, run_id, kind)
        return FileResponse(path, filename=f"{run_id[:8]}-{path.name}", media_type="application/octet-stream")

    @app.post("/api/projects/{identifier}/training/{run_id}/open-folder")
    def open_model_folder(identifier: str, run_id: str):
        path = projects.model_file(identifier, run_id, "model").parent
        if os.name != "nt":
            raise HTTPException(400, "Folder opening is available in the Windows desktop app.")
        os.startfile(str(path))
        return {"path": str(path)}

    # The existing factory may already have mounted the SPA at '/'. Keep API
    # routes ahead of that catch-all without changing their relative order.
    from starlette.routing import Mount
    app.router.routes[:] = [r for r in app.router.routes if not isinstance(r, Mount)] + [r for r in app.router.routes if isinstance(r, Mount)]
