"""Exercise the real app and real project summary contract, not renamed mocks."""
import json

import pytest
from fastapi.testclient import TestClient

from aurora_studio.app import create_app
from aurora_studio.config import Settings
from aurora_studio.store import new_id


@pytest.fixture
def project_api(tmp_path):
    data, models, web = tmp_path / 'data', tmp_path / 'models', tmp_path / 'web'
    web.mkdir()
    (web / 'index.html').write_text('<html>studio</html>')
    app = create_app(Settings(data_dir=data, model_dir=models, web_dir=web))
    store = app.state.studio.store
    voice_id = new_id()
    project = store.put('projects', {'name': 'Contract project', 'voice_id': voice_id,
                                    'dataset_ids': [], 'revision': 1})
    with TestClient(app, base_url='http://127.0.0.1:7860') as client:
        yield client, store, project, data


def test_pipeline_uses_real_summary_fields_and_precedes_static_mount(project_api):
    client, _, project, _ = project_api
    summary = client.get('/api/projects/' + project['id']).json()
    assert 'pending_seconds' in summary['stats']
    assert 'duplicates_removed' in summary['stats']
    response = client.get('/api/projects/' + project['id'] + '/pipeline')
    assert response.status_code == 200, response.text
    result = response.json()
    assert [stage['id'] for stage in result['stages']] == ['data', 'train', 'validate', 'output']
    assert not any(stage['ready'] for stage in result['stages'])


def test_new_audio_pending_seconds_display_is_not_silently_zero(project_api):
    client, store, project, data = project_api
    dataset_id = new_id()
    folder = data / 'datasets' / dataset_id
    folder.mkdir(parents=True)
    segments = [{'audio': f'{i}.wav', 'start': i * 30, 'end': (i + 1) * 30,
                 'sha256': f'{i+1:064x}', 'signal_score': 95} for i in range(3)]
    manifest = {'id': dataset_id, 'voice_id': project['voice_id'], 'segments': segments,
                'name': 'New recording', 'duration': 90, 'rejected': [],
                'source_media_id': new_id(), 'source_sha256': 'a' * 64}
    (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    store.put('datasets', manifest)
    store.update('projects', project['id'], dataset_ids=[dataset_id])
    response = client.get('/api/projects/' + project['id'] + '/pipeline')
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['stages'][0]['ready']
    assert '1.5' in result['stages'][1]['detail']


def test_interrupted_job_is_not_displayed_as_still_running(project_api):
    client, store, project, _ = project_api
    store.put('jobs', {'status': 'interrupted', 'progress': 40, 'pipeline': {
        'project_id': project['id'], 'operation': 'test', 'status': 'running',
        'steps': [{'phase': 'convert', 'label': 'Convert', 'status': 'running'}]}})
    response = client.get('/api/projects/' + project['id'] + '/pipeline')
    assert response.status_code == 200, response.text
    job = response.json()['jobs'][0]
    assert job['pipeline']['status'] == 'interrupted'
    assert job['pipeline']['steps'][0]['status'] == 'interrupted'
    assert job['retryable']
