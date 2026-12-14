import importlib.util
import io
import threading
from pathlib import Path

import pytest
import soundfile as sf

from test_studio import client, tone, import_tone, voice_body, wait_job
from aurora_studio.evaluation import intelligibility
from aurora_studio.extensions import Extensions
from aurora_studio.jobs import JobContext
from aurora_studio.store import new_id


def context(studio):
    row = studio.store.put('jobs', {'status': 'running', 'progress': 0})
    return JobContext(studio.store, row['id'], threading.Event())


def training_records(client, tone):
    studio = client.app.state.studio
    media = import_tone(client, tone)
    voice = client.post('/api/voices', json={**voice_body(media['id']), 'model_training_allowed': True}).json()
    dataset = studio.store.put('datasets', {'voice_id': voice['id'], 'duration': 30, 'segments': [{}, {}, {}]})
    run = studio.store.put('training', {'voice_id': voice['id'], 'dataset_id': dataset['id'], 'mode': 'voice',
                                      'status': 'completed', 'step': 3})
    request = {'name': 'Resume test', 'dataset_id': dataset['id'], 'mode': 'voice', 'steps': 4,
               'seed': 42, 'learning_rate': .00001, 'save_every': 1, 'resume_id': run['id']}
    return studio, media, voice, dataset, run, request


def test_archival_audio_retains_stereo_and_24bit(client, tone):
    media = import_tone(client, tone)
    assert media['source_audio_available'] is True
    archive = client.app.state.studio.media_path(media['id'], '.source.wav')
    info = sf.info(archive)
    assert (info.samplerate, info.channels, info.subtype) == (48000, 2, 'PCM_24')
    assert client.get(media['audio_url'] + '?format=source.wav').status_code == 422


def test_asr_scores_use_actual_field_names():
    scores = intelligibility('안녕하세요. AI!', '안녕하세요 ai')
    assert scores['asr_cer'] == 0 and scores['asr_wer'] == 0
    assert intelligibility('abc', 'axc')['asr_cer'] == pytest.approx(.3333)


@pytest.mark.parametrize('override,message', [({'mode': 'singing'}, 'original training mode'),
    ({'steps': 3}, 'exceed the saved step'), ({}, 'checkpoint is missing')])
def test_resume_rejects_incompatible_or_missing_state(client, tone, override, message):
    studio, media, voice, dataset, run, request = training_records(client, tone)
    with pytest.raises(ValueError, match=message):
        Extensions(studio).train({**request, **override}, context(studio))
    assert studio.store.get('training', run['id'])['status'] == 'completed'


def test_conversion_rejects_wrong_checkpoint_mode_before_worker(client, tone, monkeypatch):
    studio, media, voice, dataset, run, request = training_records(client, tone)
    ext = Extensions(studio)
    monkeypatch.setattr(ext, 'run', lambda *a, **k: pytest.fail('Must reject before invoking a model'))
    body = {'media_id': media['id'], 'voice_id': voice['id'], 'training_id': run['id'], 'mode': 'cover'}
    with pytest.raises(ValueError, match='checkpoint mode'):
        ext.convert(body, context(studio))


def test_training_permission_is_distinct_from_clone_permission(client, tone):
    media = import_tone(client, tone)
    voice = client.post('/api/voices', json=voice_body(media['id'])).json()
    row = client.post('/api/datasets', json={'name': 'No training rights', 'media_id': media['id'],
        'voice_id': voice['id'], 'single_speaker_confirmed': True}).json()
    assert 'permission' in wait_job(client, row['id'])['error']


def test_unimplemented_dataset_modes_not_advertised(client):
    response = client.post('/api/datasets', json={'name': 'unsupported', 'media_id': new_id(), 'voice_id': new_id(),
                                                'single_speaker_confirmed': True, 'mode': 'studio'})
    assert response.status_code == 422


def test_host_and_origin_read_boundaries(client):
    assert client.get('/api/media', headers={'Origin': 'https://foreign.example'}).status_code == 403
    assert client.get('/api/session', headers={'Host': 'localhost@foreign.example'}).status_code == 403
    response = client.get('/api/session')
    assert "frame-ancestors 'none'" in response.headers['content-security-policy']
    assert response.headers['cross-origin-resource-policy'] == 'same-origin'


def test_launcher_duplicate_install_guard(tmp_path):
    spec = importlib.util.spec_from_file_location('aurora_desktop_test', Path(__file__).resolve().parents[1]/'scripts/desktop_launcher.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    first, second = module.Desktop(tmp_path, lambda s: None), module.Desktop(tmp_path, lambda s: None)
    first.bundle = second.bundle = tmp_path/'empty_bundle'
    try:
        with pytest.raises(RuntimeError, match='프로그램 파일'):
            first.prepare()
        with pytest.raises(RuntimeError, match='이미 실행 중'):
            second.prepare()
    finally:
        first.stop(); second.stop()
