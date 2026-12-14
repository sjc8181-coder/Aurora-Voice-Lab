import json
import zipfile

import numpy as np
import pytest
import soundfile as sf

from test_studio import client, tone, import_tone, voice_body, wait_job
from test_release import context
from aurora_studio.audio import sha256
from aurora_studio.device import preference, set_preference
from aurora_studio.extensions import Extensions
from aurora_studio.projects import Projects
from aurora_studio.store import new_id


def setup_project(client, tone):
    media = import_tone(client, tone)
    voice = client.post('/api/voices', json={**voice_body(media['id']), 'model_training_allowed': True}).json()
    project = client.post('/api/projects', json={'name': 'Cumulative voice', 'voice_id': voice['id']}).json()
    studio = client.app.state.studio
    return studio, Projects(studio, Extensions(studio)), media, voice, project


def add_dataset(studio, voice_id, frequencies):
    identifier = new_id()
    folder = studio.settings.data_dir/'datasets'/identifier
    folder.mkdir(parents=True)
    rows = []
    t = np.arange(24000*8)/24000
    for index, frequency in enumerate(frequencies):
        path = folder/f'segment_{index:05d}.wav'
        sf.write(path, .2*np.sin(t*frequency*2*np.pi), 24000, subtype='PCM_16')
        rows.append({'audio':path.name, 'start':0, 'end':8, 'sha256':sha256(path), 'signal_score':80,
                     'speaker':'speaker_01', 'text':'', 'language':'ko'})
    row = {'id':identifier, 'name':'Synthetic fixture', 'voice_id':voice_id, 'mode':'quick',
           'duration':8*len(rows), 'segments':rows, 'rejected':[], 'source_media_id':new_id()}
    (folder/'manifest.json').write_text(json.dumps(row), encoding='utf-8')
    return studio.store.put('datasets', row)


def test_project_cumulative_snapshot_dedup_and_stable_holdout(client, tone):
    studio, projects, media, voice, project = setup_project(client, tone)
    first = add_dataset(studio, voice['id'], [210, 240, 270, 300])
    studio.store.update('projects', project['id'], dataset_ids=[first['id']], revision=1)
    one = projects.snapshot(project['id'], context(studio))
    assert len(one['segments']) == 4
    assert sum(r['split']=='validation' for r in one['segments']) == 1
    second = add_dataset(studio, voice['id'], [210, 330, 360])
    studio.store.update('projects', project['id'], dataset_ids=[first['id'], second['id']], revision=2)
    two = projects.snapshot(project['id'], context(studio))
    summary = projects.summary(project['id'])
    assert summary['stats']['segments'] == 6
    assert summary['stats']['duration'] == 48
    assert summary['stats']['duplicates_removed'] == 1
    mapping = {r['sha256']:r['split'] for r in two['segments']}
    assert all(mapping[r['sha256']]==r['split'] for r in one['segments'])
    assert projects.snapshot(project['id'], context(studio))['id'] == two['id']
    original = studio.settings.data_dir/'datasets'/first['id']/first['segments'][0]['audio']
    original.write_bytes(b'changed after snapshot')
    frozen = studio.settings.data_dir/'datasets'/one['id']/one['segments'][0]['audio']
    assert sha256(frozen) == one['segments'][0]['sha256']


def test_project_duplicate_recording_and_permission(client, tone):
    studio, projects, media, voice, project = setup_project(client, tone)
    payload = {'sources':[{'media_id':media['id']}], 'single_speaker_confirmed':True, 'quality_threshold':0}
    for attempt in range(2):
        response = client.post(f"/api/projects/{project['id']}/sources", json=payload)
        assert response.status_code == 202
        result = wait_job(client, response.json()['id'])
        assert result['status'] == 'completed', result
        assert result['result']['report']['added_recordings'] == (1 if attempt==0 else 0)
    assert projects.summary(project['id'])['revision'] == 1
    denied = client.post(f"/api/projects/{project['id']}/sources", json={**payload,'single_speaker_confirmed':False})
    assert wait_job(client, denied.json()['id'])['status'] == 'failed'
    client.post('/api/voices/'+voice['id']+'/revoke')
    assert client.post(f"/api/projects/{project['id']}/train", json={}).status_code == 400


def test_new_project_adopts_existing_datasets(client, tone):
    studio, projects, media, voice, project = setup_project(client, tone)
    assert projects.create({'name':'Another name','voice_id':voice['id']})['id'] == project['id']
    studio.store.delete('projects', project['id'])
    dataset = add_dataset(studio, voice['id'], [200, 250, 300])
    adopted = projects.create({'name':'Adopted','voice_id':voice['id']})
    assert adopted['dataset_ids'] == [dataset['id']]
    assert adopted['stats']['ready'] is True


def test_warm_start_keeps_parent_and_propagates_lineage(client, tone, monkeypatch):
    studio, projects, media, voice, project = setup_project(client, tone)
    dataset = add_dataset(studio, voice['id'], [210, 240, 270, 300])
    studio.store.update('projects', project['id'], dataset_ids=[dataset['id']], revision=1)
    parent = studio.store.put('training', {'name':'Parent','project_id':project['id'],'voice_id':voice['id'],
        'mode':'voice','status':'completed','step':7,'dataset_id':dataset['id']})
    folder = studio.settings.data_dir/'training'/parent['id']
    folder.mkdir(parents=True)
    (folder/'voice-model.pth').write_bytes(b'mock worker boundary only')
    captured = {}
    def fake_worker(op, payload, ctx, vc=False):
        captured.update(payload)
        return {'status':'completed','step':2,'checkpoint_sha256':'test-digest'}
    monkeypatch.setattr(projects.ext, 'run', fake_worker)
    request = {'mode':'voice','steps':2,'learning_rate':.00001,'save_every':1,'seed':42,
               'warm_start_id':parent['id'],'augment':True}
    result = projects.train(project['id'], request, context(studio))
    assert result['id'] != parent['id'] and result['warm_start_id'] == parent['id']
    assert result['project_revision'] == 1
    assert captured['warm_start_checkpoint'] == str(folder/'voice-model.pth')
    assert captured['augment'] is True
    assert studio.store.get('training', parent['id']) == parent
    with pytest.raises(ValueError, match='같은 목소리'):
        projects.train(project['id'], {**request,'mode':'singing'}, context(studio))


def test_export_contains_weights_and_manifest_not_recordings(client, tone):
    studio, projects, media, voice, project = setup_project(client, tone)
    run = studio.store.put('training', {'name':'Export','project_id':project['id'],'voice_id':voice['id'],
        'mode':'voice','status':'completed','step':2})
    folder = studio.settings.data_dir/'training'/run['id']
    folder.mkdir(parents=True)
    for name in ['voice-model.pth','config.yaml','dataset_manifest.json','environment.json']:
        (folder/name).write_bytes(b'export boundary test fixture')
    result = projects.export(project['id'], run['id'], context(studio))
    download = client.get(result['download_url'])
    assert download.status_code == 200
    with zipfile.ZipFile(projects.export_path(project['id'], result['export_id'])) as archive:
        assert 'voice-model.pth' in archive.namelist()
        assert 'config.yaml' in archive.namelist()
        assert not any(name.endswith('.wav') for name in archive.namelist())
        assert json.loads(archive.read('model-info.json'))['quality_improved'] is None
    with pytest.raises(ValueError):
        projects.export_path(project['id'], '../private')
    client.post('/api/voices/'+voice['id']+'/revoke')
    assert client.get(result['download_url']).status_code == 400


def test_compute_mode_persists_and_invalid_mode_is_rejected(client):
    assert client.post('/api/compute', json={'mode':'cuda'}).status_code == 200
    assert client.get('/api/compute').json()['mode'] == 'cuda'
    assert client.post('/api/compute', json={'mode':'invisible-fallback'}).status_code == 422
    assert preference(client.app.state.studio.settings.data_dir)['mode'] == 'cuda'


def test_comparison_uses_training_config_for_baseline(client, tone, monkeypatch):
    studio, projects, media, voice, project = setup_project(client, tone)
    dataset = add_dataset(studio, voice['id'], [210, 240, 270])
    studio.store.update('projects', project['id'], dataset_ids=[dataset['id']], revision=1)
    frozen = projects.snapshot(project['id'], context(studio))
    run = studio.store.put('training', {'name':'Compare','project_id':project['id'],'voice_id':voice['id'],
        'mode':'voice','status':'completed','step':2,'dataset_id':frozen['id']})
    calls = []
    def fake_worker(operation, payload, ctx, vc=False):
        calls.append(payload)
        return {'path':str(tone), 'device':'cuda:0', 'elapsed_seconds':1, 'gpu_peak_gb':1}
    monkeypatch.setattr(projects.ext,'run',fake_worker)
    result = projects.compare(project['id'],run['id'],context(studio))
    assert calls[0]['baseline_config'] == calls[1]['config']
    assert calls[0]['checkpoint'] is None and calls[1]['checkpoint'].endswith('voice-model.pth')
    assert calls[0]['seed'] == calls[1]['seed'] and calls[0]['source'] == calls[1]['source']
    assert result['comparison']['quality_improved'] is None


def test_modified_source_dataset_rejected_before_snapshot(client, tone):
    studio, projects, media, voice, project = setup_project(client, tone)
    dataset = add_dataset(studio, voice['id'], [210, 240, 270])
    studio.store.update('projects', project['id'], dataset_ids=[dataset['id']], revision=1)
    path = studio.settings.data_dir/'datasets'/dataset['id']/dataset['segments'][0]['audio']
    path.write_bytes(b'modified')
    with pytest.raises(ValueError, match='변경'):
        projects.snapshot(project['id'], context(studio))


def test_legacy_duplicate_datasets_do_not_inflate_recording_count(client, tone):
    studio, projects, media, voice, project = setup_project(client, tone)
    first = add_dataset(studio, voice['id'], [210, 240, 270])
    second = add_dataset(studio, voice['id'], [210, 240, 270])
    for dataset in (first, second):
        studio.store.update('datasets', dataset['id'], source_sha256='same-normalized-recording')
    studio.store.update('projects',project['id'],dataset_ids=[first['id'],second['id']],revision=1)
    stats = projects.summary(project['id'])['stats']
    assert stats['recordings'] == 1 and stats['segments'] == 3
    assert stats['duration'] == 24 and stats['duplicates_removed'] == 3
