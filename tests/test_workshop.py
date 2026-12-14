from pathlib import Path
from types import SimpleNamespace

import pytest

from aurora_studio.store import Store, new_id
from aurora_studio.workshop import VoiceWorkshop, WorkshopTestRequest, WorkshopContinueRequest


@pytest.fixture
def workshop(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    store = Store(data / 'studio.sqlite3')
    voice = {'id': new_id(), 'model_training_allowed': True, 'name': 'Test voice'}
    project = store.put('projects', {'name': 'Test project', 'voice_id': voice['id'],
                                    'dataset_ids': [], 'revision': 1, 'events': []})
    run = store.put('training', {'name': 'Legacy learned voice', 'voice_id': voice['id'],
        'project_id': None, 'status': 'completed', 'step': 500, 'steps': 500, 'mode': 'voice',
        'dataset_id': new_id(), 'project_revision': 1, 'dataset_hashes': []})
    folder = data / 'training' / run['id']
    folder.mkdir(parents=True)
    for name in ('voice-model.pth', 'config.yaml', 'checkpoint.pth'):
        (folder / name).write_bytes(b'test')
    studio = SimpleNamespace(settings=SimpleNamespace(data_dir=data, model_dir=tmp_path / 'models'),
                             store=store, get_voice_for_use=lambda _: voice)
    ext = SimpleNamespace()
    return VoiceWorkshop(studio, ext), project, run, ext


def test_legacy_model_is_linked_without_duplicating_weights(workshop):
    w, project, run, _ = workshop
    actual = w.store.get('training', run['id'])
    assert actual['project_id'] == project['id']
    assert actual['legacy_project_link'] is True
    assert len(w.store.list('training')) == 1
    assert w.summary(project['id'])['runs'][0]['usable'] is True


def test_saved_weights_are_directly_accessible_and_selection_persists(workshop):
    w, project, run, _ = workshop
    assert w.model_file(project['id'], run['id'], 'model').name == 'voice-model.pth'
    w.select(project['id'], run['id'])
    assert w.summary(project['id'])['active_training_id'] == run['id']


def test_unknown_file_and_wrong_project_are_rejected(workshop):
    w, project, run, _ = workshop
    with pytest.raises(ValueError):
        w.model_file(project['id'], run['id'], '../studio.sqlite3')
    other = w.store.put('projects', {**project, 'id': new_id()})
    with pytest.raises(ValueError):
        w.saved_run(other['id'], run['id'])


def test_record_without_model_is_not_usable(workshop):
    w, project, run, _ = workshop
    w.model_file(project['id'], run['id'], 'model').unlink()
    assert not w.summary(project['id'])['runs'][0]['usable']
    with pytest.raises(ValueError):
        w.select(project['id'], run['id'])


def test_continue_same_data_resumes_selected_checkpoint(workshop, monkeypatch):
    w, project, run, ext = workshop
    calls = []
    ext.train = lambda body, ctx: calls.append(body) or {**run, 'id': run['id'], 'status': 'completed'}
    monkeypatch.setattr(w, 'compare', lambda *args: {})
    w.continue_training(project['id'], {'training_id': run['id'], 'additional_steps': 200}, object())
    assert calls[0]['resume_id'] == run['id']
    assert calls[0]['steps'] == 700
    assert calls[0]['mode'] == 'voice'


def test_preview_failure_keeps_saved_model(workshop, monkeypatch):
    w, project, run, _ = workshop
    def failed(*args):
        raise ValueError('Preview temporarily unavailable')
    monkeypatch.setattr(w, 'compare', failed)
    result = w._preview_after_training(project['id'], run, object())
    assert result['status'] == 'completed'
    assert 'Preview' in result['preview_error']
    assert w.saved_run(project['id'], run['id'])


def test_workshop_input_bounds():
    for kwargs in ({'steps': 0}, {'key': 13}, {'similarity': float('nan')}, {'kind': 'invalid'}):
        with pytest.raises(ValueError):
            WorkshopTestRequest(training_id=new_id(), **kwargs)
    with pytest.raises(ValueError):
        WorkshopContinueRequest(training_id=new_id(), additional_steps=0)


def test_song_uses_selected_weights_without_claiming_pitch_conditioning(workshop):
    w, project, run, ext = workshop
    media = w.store.put('media', {'name': 'Test song'})
    result = w.store.put('results', {'name': 'Test output', 'provenance': {}})
    captured = []
    ext.convert = lambda body, ctx: captured.append(body) or {'artifacts': [result]}
    output = w.test(project['id'], WorkshopTestRequest(training_id=run['id'], kind='song', media_id=media['id']).model_dump(), object())
    assert captured[0]['training_id'] == run['id']
    assert captured[0]['_model_mode'] == 'voice'
    assert captured[0]['mode'] == 'cover'
    assert output['warning']
    assert w.store.get('results', result['id'])['provenance']['pitch_conditioned'] is False


def test_new_data_forks_from_selected_weights(workshop, monkeypatch):
    from aurora_studio.projects import Projects
    w, project, run, ext = workshop
    w.store.update('projects', project['id'], revision=2)
    captured = []
    monkeypatch.setattr(Projects, 'train', lambda self, identifier, body, ctx: captured.append(body) or run)
    monkeypatch.setattr(w, 'compare', lambda *args: {})
    w.continue_training(project['id'], {'training_id': run['id'], 'additional_steps': 300}, object())
    assert captured[0]['warm_start_id'] == run['id']
    assert captured[0]['steps'] == 300
    assert w.model_file(project['id'], run['id'], 'model').exists()


def test_legacy_comparison_passes_real_worker_contract(workshop):
    import json
    w, project, run, ext = workshop
    dataset = w.data / 'datasets' / run['dataset_id']
    dataset.mkdir(parents=True)
    (dataset / 'heldout.wav').write_bytes(b'heldout')
    w.store.put('datasets', {'id': run['dataset_id'], 'name': 'Legacy dataset'})
    (w.data / 'training' / run['id'] / 'dataset_manifest.json').write_text(
        json.dumps({'validation': [{'audio': 'heldout.wav'}]}), encoding='utf-8')
    voice = {'reference_id': new_id(), 'model_training_allowed': True}
    w._studio.get_voice_for_use = lambda _: voice
    w._studio.media_path = lambda _: dataset / 'heldout.wav'
    calls = []
    ext.run = lambda op, payload, ctx, **kwargs: calls.append(payload) or {'path': str(dataset / 'heldout.wav')}
    ext._register = lambda *args: w.store.put('results', {'provenance': args[-1]})
    result = w.compare(project['id'], run['id'], SimpleNamespace(id=new_id(), check=lambda: None))
    assert len(result['artifacts']) == 2
    assert all(p['cfg'] == .7 and p['auto_key'] is False for p in calls)
    assert calls[0]['baseline_config'] and calls[1]['checkpoint'].endswith('voice-model.pth')


def test_extension_worker_forces_utf8_file_decoding(workshop, monkeypatch):
    import json
    from aurora_studio.extensions import Extensions
    w, project, run, ext = workshop
    captured = {}
    class Process:
        returncode = 0
        def __init__(self, args, **kwargs):
            captured.update(kwargs['env'])
            payload = json.loads(Path(args[-1]).read_text(encoding='utf-8'))
            Path(payload['result_path']).write_text('{"ok":true}', encoding='utf-8')
        def poll(self):
            return 0
    monkeypatch.setattr('aurora_studio.extensions.subprocess.Popen', Process)
    result = Extensions(w._studio).run('encoding_test', {}, SimpleNamespace(id=new_id(), check=lambda: None))
    assert result['ok'] and captured['PYTHONUTF8'] == '1'


def test_store_closes_database_handle_at_end_of_operation(tmp_path):
    import sqlite3
    store = Store(tmp_path / 'studio.sqlite3')
    with store.connection() as connection:
        assert connection.execute('SELECT 1').fetchone() == (1,)
    with pytest.raises(sqlite3.ProgrammingError, match='closed'):
        connection.execute('SELECT 1')
