import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from aurora_studio.pipeline import SeparationCache, StageContext, StageJournal, run_stage_worker
from aurora_studio.pipeline_workshop import PipelineWorkshop
from aurora_studio.store import Store, new_id


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.delenv('AURORA_CACHE_DIR', raising=False)
    data = tmp_path / 'data'
    data.mkdir()
    store = Store(data / 'test.sqlite3')
    job = store.put('jobs', {'status': 'running', 'progress': 0})
    ctx = SimpleNamespace(id=job['id'], check=lambda: None,
                          progress=lambda n, p: store.update('jobs', job['id'], progress=n, phase=p))
    ext = SimpleNamespace(root=tmp_path, vc_python=tmp_path / 'python.exe', calls=0,
                          studio=SimpleNamespace(settings=SimpleNamespace(data_dir=data, model_dir=tmp_path / 'models')))
    source = data / 'source.wav'
    source.write_bytes(b'original song')

    def worker(operation, payload, context, vc=False):
        ext.calls += 1
        folder = data / 'jobs' / context.id / f'worker-{ext.calls}'
        folder.mkdir(parents=True)
        vocals, backing = folder / 'vocals.wav', folder / 'instrumental.wav'
        vocals.write_bytes(b'vocal samples')
        backing.write_bytes(b'backing samples')
        return {'vocals': str(vocals), 'instrumental': str(backing), 'device': 'cuda'}

    ext._run_worker = worker
    return ext, ctx, store, {'source': str(source), 'output': str(data / 'jobs' / job['id'])}


def test_identical_song_reuses_verified_stems(rig):
    ext, ctx, _, payload = rig
    first = run_stage_worker(ext, 'separate', payload, ctx, vc=True)
    second = run_stage_worker(ext, 'separate', {**payload, 'output': 'a-new-job-directory'}, ctx, vc=True)
    assert ext.calls == 1
    assert second['cache_hit'] is True
    assert second['device'] == 'cache'
    assert Path(second['vocals']).read_bytes() == Path(first['vocals']).read_bytes()


def test_changed_content_invalidates_cache(rig):
    ext, ctx, _, payload = rig
    run_stage_worker(ext, 'separate', payload, ctx)
    Path(payload['source']).write_bytes(b'a different song')
    run_stage_worker(ext, 'separate', payload, ctx)
    assert ext.calls == 2


def test_changed_controls_invalidate_cache(rig):
    ext, ctx, _, payload = rig
    cache = SeparationCache(ext)
    assert cache.key(payload) != cache.key({**payload, 'shifts': 1})


def test_changed_engine_invalidates_cache(rig):
    ext, _, _, payload = rig
    scripts = ext.root / 'scripts'
    scripts.mkdir()
    worker = scripts / 'extension_worker.py'
    worker.write_text('version one')
    first = SeparationCache(ext).key(payload)
    worker.write_text('version two')
    assert SeparationCache(ext).key(payload) != first


def test_corrupt_stem_is_recomputed(rig):
    ext, ctx, _, payload = rig
    run_stage_worker(ext, 'separate', payload, ctx)
    cache = SeparationCache(ext)
    cached = cache.load(cache.key(payload))
    Path(cached['result']['vocals']).write_bytes(b'broken samples')
    result = run_stage_worker(ext, 'separate', payload, ctx)
    assert ext.calls == 2
    assert not result.get('cache_hit')


def test_cache_paths_cannot_escape_entry(rig):
    ext, ctx, _, payload = rig
    run_stage_worker(ext, 'separate', payload, ctx)
    cache = SeparationCache(ext)
    key = cache.key(payload)
    path = cache.root / key / 'manifest.json'
    value = json.loads(path.read_text())
    value['files'][0]['path'] = payload['source']
    path.write_text(json.dumps(value))
    assert cache.load(key) is None


def test_training_and_conversion_are_never_cached(rig):
    ext, ctx, _, payload = rig
    for operation in ('convert', 'convert', 'train', 'train'):
        run_stage_worker(ext, operation, payload, ctx)
    assert ext.calls == 4


def test_cache_budget_failure_keeps_conversion_working(rig, monkeypatch):
    ext, ctx, _, payload = rig
    monkeypatch.setattr('aurora_studio.pipeline.CACHE_LIMIT', 1)
    result = run_stage_worker(ext, 'separate', payload, ctx)
    assert Path(result['vocals']).is_file()
    assert SeparationCache(ext).load(SeparationCache(ext).key(payload)) is None


def test_cache_is_independent_of_job_files(rig):
    ext, ctx, _, payload = rig
    first = run_stage_worker(ext, 'separate', payload, ctx)
    Path(first['vocals']).write_bytes(b'modified job file')
    cached = run_stage_worker(ext, 'separate', payload, ctx)
    assert cached['cache_hit']
    assert Path(cached['vocals']).read_bytes() == b'vocal samples'


def test_persisted_journal_records_reuse_and_preserves_progress(rig):
    ext, ctx, store, payload = rig
    journal = StageJournal(store, ctx.id, new_id(), 'test')
    staged = StageContext(ctx, journal)
    staged.progress(20, 'separating')
    run_stage_worker(ext, 'separate', payload, staged)
    run_stage_worker(ext, 'separate', payload, staged)
    journal.finish('completed')
    saved = store.get('jobs', ctx.id)
    assert saved['progress'] == 20
    assert saved['pipeline']['status'] == 'completed'
    assert saved['pipeline']['cache_hits'] == 1
    assert saved['pipeline']['steps'][-1]['status'] == 'cached'


def test_worker_failure_records_exact_stage(rig):
    ext, ctx, store, payload = rig
    def fail(*args, **kwargs):
        raise ValueError('worker unavailable')
    ext._run_worker = fail
    journal = StageJournal(store, ctx.id, new_id(), 'test')
    with pytest.raises(ValueError, match='worker unavailable'):
        run_stage_worker(ext, 'convert', payload, StageContext(ctx, journal))
    assert store.get('jobs', ctx.id)['pipeline']['steps'][-1]['status'] == 'failed'


def test_training_cannot_be_blindly_retried(rig):
    _, ctx, store, _ = rig
    project_id = new_id()
    store.update('jobs', ctx.id, status='failed', pipeline={'project_id': project_id},
                 pipeline_request={'operation': 'train', 'body': {}})
    workshop = object.__new__(PipelineWorkshop)
    workshop._studio = SimpleNamespace(store=store)
    workshop.authorized = lambda identifier: None
    with pytest.raises(ValueError, match='continue-training'):
        workshop.retry(project_id, ctx.id)


def test_foreign_project_job_cannot_be_accessed(rig):
    _, ctx, store, _ = rig
    store.update('jobs', ctx.id, pipeline={'project_id': new_id()})
    workshop = object.__new__(PipelineWorkshop)
    workshop._studio = SimpleNamespace(store=store)
    workshop.authorized = lambda identifier: None
    with pytest.raises(ValueError, match='does not belong'):
        workshop.pipeline_job(new_id(), ctx.id)


def test_cancelled_context_never_runs_worker(rig):
    ext, ctx, _, payload = rig
    def stop():
        raise RuntimeError('stop requested')
    ctx.check = stop
    with pytest.raises(RuntimeError, match='stop requested'):
        run_stage_worker(ext, 'separate', payload, ctx)
    assert ext.calls == 0
