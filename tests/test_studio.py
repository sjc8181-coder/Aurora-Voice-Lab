import io
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from aurora_studio.app import create_app
from aurora_studio.audio import analyze, extract_reference, normalize, process_audio, sniff_media
from aurora_studio.config import Settings
from aurora_studio.jobs import JobQueue
from aurora_studio.store import Store, new_id, valid_id
from aurora_studio.text import normalize_text, split_sentences


@pytest.fixture
def client(tmp_path):
    app = create_app(Settings(tmp_path / "data", tmp_path / "models", tmp_path / "web"))
    with TestClient(app, base_url="http://127.0.0.1") as c:
        c.headers["X-Aurora-Token"] = c.get("/api/session").json()["token"]
        yield c


@pytest.fixture
def tone(tmp_path):
    path = tmp_path / "tone.wav"
    sr = 24000
    t = np.arange(sr * 6) / sr
    x = (0.2 * np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    sf.write(path, x, sr)
    return path


def wait_job(client, identifier):
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        row = client.get('/api/jobs/' + identifier).json()
        if row['status'] not in {'queued', 'running'}:
            return row
        time.sleep(0.05)
    pytest.fail('Job did not terminate within 25 seconds')


def import_tone(client, path):
    with path.open('rb') as stream:
        response = client.post('/api/media', files={'file': ('tone.wav', stream, 'audio/wav')})
    assert response.status_code == 202
    job = wait_job(client, response.json()['id'])
    assert job['status'] == 'completed', job
    return job['result']


def voice_body(identifier):
    return {'name': 'Synthetic test signal', 'media_id': identifier, 'start': 0, 'end': 5,
            'consent': True, 'single_speaker': True, 'rights_note': 'Project-generated synthetic signal'}


def test_health_and_csrf_boundary(client):
    assert client.get('/health').json()['local_processing'] is True
    assert client.post('/api/models/unload', headers={'X-Aurora-Token': 'bad'}).status_code == 403
    assert client.post('/api/models/unload', headers={'Origin': 'https://evil.example'}).status_code == 403
    assert client.get('/api/session', headers={'Host': 'evil.example'}).status_code == 403


@pytest.mark.parametrize('value', ['../../etc/passwd', '..\\secret', 'bad', '', '0' * 31])
def test_identifier_path_traversal(value):
    with pytest.raises(ValueError):
        valid_id(value)


def test_upload_analyze_profile_and_exports(client, tone):
    media = import_tone(client, tone)
    assert media['analysis']['sample_rate'] == 24000
    assert abs(media['analysis']['duration'] - 6) < 0.01
    response = client.post('/api/voices', json=voice_body(media['id']))
    assert response.status_code == 201, response.text
    voice = response.json()
    assert voice['method'] == 'instant_reference'
    assert len(voice['provenance_hash']) == 64
    audio = client.get(voice['reference_url'])
    assert audio.status_code == 200
    data, sr = sf.read(io.BytesIO(audio.content))
    assert len(data) == 5 * sr
    assert client.get('/api/voices').json()[0]['id'] == voice['id']


def test_consent_expiry_and_revocation_enforced(client, tone):
    media = import_tone(client, tone)
    body = voice_body(media['id'])
    assert client.post('/api/voices', json={**body, 'consent': False}).status_code == 400
    assert client.post('/api/voices', json={**body, 'single_speaker': False}).status_code == 400
    assert client.post('/api/voices', json={**body, 'expires_at': '2000-01-01T00:00:00Z'}).status_code == 400
    assert client.post('/api/voices', json={**body, 'expires_at': 'bad'}).status_code == 422
    assert client.post('/api/voices', json={**body, 'expires_at': '2030-01-01'}).status_code == 422
    voice = client.post('/api/voices', json=body).json()
    assert client.post('/api/voices/' + voice['id'] + '/revoke').status_code == 200
    assert client.post('/api/generate', json={'text': 'test', 'model_id': 'qwen-base', 'voice_id': voice['id']}).status_code == 400


def test_versioning_keeps_previous_reference(client, tone):
    media = import_tone(client, tone)
    v1 = client.post('/api/voices', json=voice_body(media['id'])).json()
    v2 = client.post('/api/voices', json={**voice_body(media['id']), 'parent_voice_id': v1['id']}).json()
    assert v2['version'] == 2 and v2['family_id'] == v1['family_id']
    assert client.get(v1['reference_url']).status_code == 200


def test_malformed_upload_rejected_without_fake_success(client):
    job = client.post('/api/media', files={'file': ('fake.wav', b'<html>' + b'x' * 64, 'audio/wav')}).json()
    assert wait_job(client, job['id'])['status'] == 'failed'
    assert client.get('/api/media').json() == []
    assert client.post('/api/media', files={'file': ('bad.exe', b'x' * 100)}).status_code == 415


def test_remote_playlist_rejected(tmp_path):
    source = tmp_path / 'network.wav'
    source.write_text('#EXTM3U\nhttp://127.0.0.1/private\n')
    with pytest.raises(ValueError):
        sniff_media(source)


def test_silence_is_finite_and_low_quality(tmp_path):
    source = tmp_path / 'silence.wav'
    sf.write(source, np.zeros(24000 * 5), 24000)
    metrics = analyze(source)
    assert metrics['signal_score'] <= 15
    assert np.isfinite(metrics['rms_dbfs'])
    with pytest.raises(ValueError):
        extract_reference(source, tmp_path / 'ref.wav', 0, 4)


def test_decoder_duration_limit(tone, tmp_path):
    destination = tmp_path / 'too-long.wav'
    with pytest.raises(ValueError):
        normalize(tone, destination, max_seconds=3)
    assert not destination.exists()


def test_audio_output_and_invalid_values():
    wave = process_audio(np.array([0.2, -0.4, 1.2, 0.3] * 100), 24000, gain_db=6)
    assert np.max(np.abs(wave)) <= 0.981
    with pytest.raises(ValueError):
        process_audio(np.array([float('nan')]), 24000)


@pytest.mark.parametrize('field,value', [('speed', 0), ('pitch', 100), ('text', ' '), ('seed', -1), ('model_id', '../../evil')])
def test_generation_bounds(client, field, value):
    assert client.post('/api/generate', json={'text': 'hello', field: value}).status_code == 422


def test_missing_model_is_reported(client):
    response = client.post('/api/generate', json={'text': 'hello'})
    job = wait_job(client, response.json()['id'])
    assert job['status'] == 'failed' and 'Install' in job['error']


def test_job_cancellation_and_restart_recovery(tmp_path):
    store = Store(tmp_path / 'jobs.sqlite3')
    previous = store.put('jobs', {'status': 'running'})
    queue = JobQueue(store)
    assert store.get('jobs', previous['id'])['status'] == 'interrupted'
    started = threading.Event()
    def task(ctx):
        started.set()
        while True:
            ctx.check()
            time.sleep(0.01)
    job = queue.submit('test', 'cancellation', task)
    assert started.wait(2)
    queue.cancel(job['id'])
    queue.shutdown()
    assert store.get('jobs', job['id'])['status'] == 'cancelled'


def test_korean_text_and_long_script():
    assert normalize_text('AI와 15kg') == '에이아이와 15킬로그램'
    assert normalize_text('MAIL API') == 'MAIL 에이피아이'
    long = '가' * 500
    chunks = split_sentences(long)
    assert ''.join(chunks) == long and max(map(len, chunks)) <= 180
