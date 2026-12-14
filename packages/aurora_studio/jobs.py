from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from .store import Store, utcnow

log = logging.getLogger("aurora.jobs")


class Cancelled(Exception):
    pass


class JobContext:
    def __init__(self, store: Store, identifier: str, event: threading.Event):
        self.store, self.id, self.event = store, identifier, event

    def check(self) -> None:
        if self.event.is_set():
            raise Cancelled("Cancelled by user.")

    def progress(self, progress: int, phase: str) -> None:
        self.check()
        self.store.update("jobs", self.id, progress=max(0, min(99, progress)), phase=phase)


class JobQueue:
    """Serialize GPU work; retain terminal states and recover interrupted jobs."""

    def __init__(self, store: Store):
        self.store = store
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="aurora-worker")
        self.events: dict[str, threading.Event] = {}
        self.lock = threading.Lock()
        self.closed = False
        for job in store.list("jobs", 100000):
            if job["status"] in {"queued", "running"}:
                store.update("jobs", job["id"], status="interrupted", phase="interrupted",
                             error="The application stopped before this job finished. Please run it again.",
                             finished_at=utcnow())

    def submit(self, kind: str, title: str, function: Callable[[JobContext], Any]) -> dict[str, Any]:
        with self.lock:
            if self.closed:
                raise ValueError("The application is shutting down.")
            if len(self.events) >= 8:
                raise ValueError("The queue is full. Wait for a job to finish.")
            job = self.store.put("jobs", {"kind": kind, "title": title, "status": "queued", "progress": 0,
                                           "phase": "queued", "error": None, "result": None})
            event = threading.Event()
            self.events[job["id"]] = event
            self.pool.submit(self._run, job["id"], event, function)
        return job

    def _run(self, identifier: str, event: threading.Event, function: Callable[[JobContext], Any]) -> None:
        ctx = JobContext(self.store, identifier, event)
        try:
            ctx.check()
            self.store.update("jobs", identifier, status="running", started_at=utcnow(), phase="starting")
            result = function(ctx)
            ctx.check()
            self.store.update("jobs", identifier, status="completed", progress=100, phase="completed", result=result)
        except Cancelled:
            self.store.update("jobs", identifier, status="cancelled", phase="cancelled")
        except Exception as exc:
            # Do not log user text, reference paths, or raw model exception messages.
            log.error("job_failed id=%s type=%s", identifier, type(exc).__name__)
            if "out of memory" in str(exc).lower():
                message = "GPU memory is full. Close GPU-intensive applications, unload the model, and retry."
            elif isinstance(exc, (ValueError, FileNotFoundError)):
                message = str(exc)[:350]
            elif type(exc).__name__ == 'LibsndfileError':
                message = '오디오 파일 읽기/쓰기에 실패했습니다. 저장 공간과 접근 권한을 확인해 주세요. 진단 기록이 저장되었습니다.'
            else:
                message = f"{type(exc).__name__}: processing failed. Check model installation and the input file, then retry."
            import traceback
            from pathlib import Path
            locations = [{'file': Path(frame.filename).name, 'line': frame.lineno, 'function': frame.name}
                         for frame in traceback.extract_tb(exc.__traceback__)]
            self.store.update("jobs", identifier, status="failed", phase="failed", error=message,
                              diagnostic={'type': type(exc).__name__, 'locations': locations})
        finally:
            self.store.update("jobs", identifier, finished_at=utcnow())
            with self.lock:
                self.events.pop(identifier, None)

    def cancel(self, identifier: str) -> dict[str, Any]:
        job = self.store.get("jobs", identifier)
        with self.lock:
            if event := self.events.get(job["id"]):
                event.set()
                return self.store.update("jobs", identifier, cancel_requested=True)
        return job

    def shutdown(self, wait: bool = True) -> None:
        with self.lock:
            self.closed = True
            for event in self.events.values():
                event.set()
        self.pool.shutdown(wait=wait, cancel_futures=False)
