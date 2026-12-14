from __future__ import annotations

import argparse
import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from aurora_studio.config import Settings
from aurora_studio.jobs import JobContext
from aurora_studio.models import ModelManager
from aurora_studio.store import Store


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", default=["qwen-custom", "qwen-base"])
    args = parser.parse_args()
    settings = Settings.default()
    settings.prepare()
    store = Store(settings.database)
    manager = ModelManager(settings)
    for identifier in args.models:
        if manager.manifest(identifier):
            print(identifier + " already installed", flush=True)
            continue
        job = store.put("jobs", {"kind": "model_install", "title": identifier, "status": "running", "progress": 0})
        ctx = JobContext(store, job["id"], threading.Event())
        try:
            result = manager.install(identifier, ctx)
            store.update("jobs", job["id"], status="completed", progress=100, result=result)
            print(result, flush=True)
        except Exception as exc:
            store.update("jobs", job["id"], status="failed", error=type(exc).__name__)
            raise
