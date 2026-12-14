"""Persistent stage journals and verified, bounded separation reuse.

GPU work remains on the existing single-worker queue. Only source separation
is cached: learned model inference and training always execute normally.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from .store import utcnow


CACHE_LIMIT = 6 * 1024 ** 3
CACHE_SCHEMA = 1
LABELS = {
    'preparing': '입력·권한 확인', 'training': 'GPU 학습',
    'generating_test_sentence': '테스트 문장 생성', 'separate': '보컬·반주 분리',
    'separating': '보컬·반주 분리 준비', 'convert': '학습 목소리 변환',
    'converting': '변환 준비', 'mixing': '원곡 반주 믹싱',
    'mastering': '최종 음량 처리', 'publish': '결과 저장',
    'analyze': '음성 분석', 'diarize': '화자 분리', 'train': 'GPU 학습',
    'compare': '학습 전후 비교', 'snapshot': '학습 데이터 고정',
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


class StageJournal:
    def __init__(self, store, job_id: str, project_id: str, operation: str):
        self.store, self.job_id = store, job_id
        self.start = time.monotonic()
        self.stage_start = self.start
        self.state = {'schema': 1, 'project_id': project_id, 'operation': operation,
                      'status': 'running', 'started_at': utcnow(), 'steps': [],
                      'cache_hits': 0, 'avoided_compute_seconds': 0.0}
        self.save()

    def save(self):
        self.state['elapsed_seconds'] = round(time.monotonic() - self.start, 3)
        self.state['updated_at'] = utcnow()
        # Store.update uses a transaction and preserves worker-written progress.
        self.store.update('jobs', self.job_id, pipeline=self.state)

    def begin(self, phase: str):
        if self.state['steps'] and self.state['steps'][-1]['status'] == 'running':
            if self.state['steps'][-1]['phase'] == phase:
                return
            self.end()
        self.stage_start = time.monotonic()
        self.state['steps'].append({'phase': phase, 'label': LABELS.get(phase, phase),
                                    'status': 'running', 'started_at': utcnow()})
        self.save()

    def end(self, status='completed', **details):
        if self.state['steps'] and self.state['steps'][-1]['status'] == 'running':
            self.state['steps'][-1].update(status=status, ended_at=utcnow(),
                elapsed_seconds=round(time.monotonic() - self.stage_start, 3), **details)
            if status == 'cached':
                self.state['cache_hits'] += 1
                self.state['avoided_compute_seconds'] += details.get('saved_seconds', 0)
            self.save()

    def finish(self, status: str, error: str | None = None):
        self.end('completed' if status == 'completed' else status)
        self.state.update(status=status, finished_at=utcnow())
        if error:
            self.state['error'] = error[:1000]
        self.save()


class StageContext:
    def __init__(self, context, journal: StageJournal):
        self._context = context
        self.pipeline_journal = journal

    def __getattr__(self, name):
        return getattr(self._context, name)

    def progress(self, value, phase):
        self.pipeline_journal.begin(phase)
        self._context.progress(value, phase)


class SeparationCache:
    """Content-addressed cache. Never load cached Python or model objects."""
    def __init__(self, extensions):
        self.ext = extensions
        self.data = extensions.studio.settings.data_dir.resolve()
        cache = os.environ.get('AURORA_CACHE_DIR')
        self.root = (Path(cache) if cache else extensions.studio.settings.model_dir.parent / 'cache') / 'pipeline-v1'

    def key(self, payload) -> str | None:
        source = Path(payload.get('source', ''))
        if not source.is_file():
            return None
        ignored = {'source', 'output', 'output_dir', 'directory', 'destination',
                   'job_id', 'data_dir', 'model_dir', 'result_path', 'error_path'}
        controls = {k: v for k, v in payload.items() if k not in ignored}
        # Include the implementation and dependency lock, not just the song ID.
        engine = {}
        for relative in ('scripts/extension_worker.py', 'requirements-conversion.lock'):
            path = self.ext.root / relative
            if path.is_file():
                engine[relative] = digest(path)
        python = self.ext.vc_python
        if python.is_file():
            st = python.stat()
            engine['runtime'] = [str(python.resolve()), st.st_size, st.st_mtime_ns]
        value = {'schema': CACHE_SCHEMA, 'source': digest(source),
                 'controls': controls, 'engine': engine}
        return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()

    def load(self, key):
        if not key:
            return None
        folder = (self.root / key).resolve()
        try:
            manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
            if manifest.get('key') != key or manifest.get('schema') != CACHE_SCHEMA:
                return None
            files = manifest['files']
            if len(files) < 2:
                return None
            for item in files:
                path = Path(item['path']).resolve()
                if not path.is_relative_to(folder) or not path.is_file():
                    return None
                if path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
                    return None
            return manifest
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def store(self, key, result, elapsed):
        if not key:
            return False
        paths = []

        def collect(value):
            if isinstance(value, dict):
                for child in value.values():
                    collect(child)
            elif isinstance(value, list):
                for child in value:
                    collect(child)
            elif isinstance(value, str):
                path = Path(value)
                try:
                    if path.is_file() and path.resolve().is_relative_to(self.data / 'jobs'):
                        if path.resolve() not in paths:
                            paths.append(path.resolve())
                except OSError:
                    pass

        collect(result)
        if len(paths) < 2:
            return False
        required = sum(p.stat().st_size for p in paths)
        self.root.mkdir(parents=True, exist_ok=True)
        used = sum(p.stat().st_size for p in self.root.glob('*/*') if p.is_file())
        if used + required > CACHE_LIMIT or shutil.disk_usage(self.root).free < required + 512 * 1024 ** 2:
            return False
        # An invalid existing entry is not trusted or overwritten. Future
        # requests recompute normally; no automatic deletion of user files.
        destination = self.root / key
        if destination.exists():
            return False
        temporary = self.root / ('pending-' + uuid.uuid4().hex)
        temporary.mkdir()
        mapping, files = {}, []
        try:
            for index, path in enumerate(paths):
                name = f'{index:02d}{path.suffix}'
                target = temporary / name
                # Copies make the verified cache independent of mutable job files.
                shutil.copy2(path, target)
                final = str((destination / name).resolve())
                mapping[str(path)] = final
                files.append({'path': final, 'bytes': target.stat().st_size, 'sha256': digest(target)})

            def replace(value):
                if isinstance(value, dict):
                    return {k: replace(v) for k, v in value.items()}
                if isinstance(value, list):
                    return [replace(v) for v in value]
                if isinstance(value, str):
                    try:
                        return mapping.get(str(Path(value).resolve()), value)
                    except OSError:
                        return value
                return value

            manifest = {'schema': CACHE_SCHEMA, 'key': key, 'created_at': utcnow(),
                        'compute_seconds': round(elapsed, 3), 'files': files,
                        'result': replace(result)}
            (temporary / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')
            temporary.rename(destination)
            return True
        finally:
            # Only our UUID temporary directory, and only files we created.
            if temporary.exists() and temporary.resolve().parent == self.root.resolve():
                for item in temporary.iterdir():
                    if item.is_file() and not item.is_symlink():
                        item.unlink()
                temporary.rmdir()


def run_stage_worker(extensions, operation, payload, ctx, vc=False):
    journal = getattr(ctx, 'pipeline_journal', None)
    ctx.check()
    if journal:
        journal.begin(operation)
    started = time.monotonic()
    cache, key, entry = None, None, None
    warning = None
    try:
        if operation == 'separate':
            cache = SeparationCache(extensions)
            try:
                key = cache.key(payload)
                entry = cache.load(key)
            except (OSError, ValueError, TypeError) as exc:
                warning = f'Cache unavailable: {type(exc).__name__}'
        ctx.check()
        if entry:
            result = {**entry['result'], 'cache_hit': True,
                      'cached_compute_seconds': entry['compute_seconds'],
                      'elapsed_seconds': round(time.monotonic() - started, 3),
                      'device': 'cache', 'gpu_peak_gb': 0}
            if journal:
                journal.end('cached', saved_seconds=entry['compute_seconds'], cache_key=key)
            return result
        result = extensions._run_worker(operation, payload, ctx, vc=vc)
        ctx.check()
        computed = time.monotonic() - started
        stored = False
        if cache:
            try:
                stored = cache.store(key, result, computed)
            except (OSError, ValueError, TypeError) as exc:
                warning = f'Cache write skipped: {type(exc).__name__}'
        if journal:
            journal.end(cache_hit=False, cache_stored=stored, cache_warning=warning)
        return result
    except Exception as exc:
        if journal:
            cancelled = type(exc).__name__ in {'Cancelled', 'CancelledError'}
            journal.end('cancelled' if cancelled else 'failed', error=str(exc)[:1000])
        raise
