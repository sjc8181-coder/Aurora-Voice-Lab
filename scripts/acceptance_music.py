"""Exercise actual cover separation/conversion with rights-cleared synthetic backing."""
from __future__ import annotations
import json
import sys
import threading
import time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'packages'))
from aurora_studio.config import Settings
from aurora_studio.extensions import Extensions
from aurora_studio.jobs import JobContext
from aurora_studio.service import Studio


if __name__ == '__main__':
    studio = Studio(Settings.default(), enable_queue=False)
    ext = Extensions(studio)
    voice = next(v for v in studio.store.list('voices') if v['name'].startswith('합성 테스트'))
    speech, sr = sf.read(studio.media_path(voice['media_id']), dtype='float32')
    from math import gcd
    divisor = gcd(sr, 44100)
    speech = resample_poly(speech, 44100//divisor, sr//divisor)
    sr = 44100
    t = np.arange(len(speech))/sr
    chords = [(261.63,329.63,392.0),(220,261.63,329.63),(174.61,220,261.63),(196,246.94,293.66)]
    backing = np.zeros((len(t),2), dtype=np.float32)
    for index in range(int(t[-1]/2)+1):
        local = t-index*2
        mask = (local>=0)&(local<2)
        for note_index, hz in enumerate(chords[index%4]):
            pluck = np.sin(2*np.pi*hz*local[mask]) * np.exp(-2*local[mask]) * .028
            backing[mask,note_index%2] += pluck
            backing[mask,1-note_index%2] += pluck*.6
    mixed = speech[:,None]*.75 + backing
    fixture = studio.settings.data_dir/'fixtures/synthetic-speech-with-original-music.wav'
    fixture.parent.mkdir(exist_ok=True)
    sf.write(fixture,mixed,sr,subtype='PCM_24')
    staging = studio.settings.data_dir/'music-ingest.wav'
    import shutil
    shutil.copy2(fixture,staging)
    row = studio.store.put('jobs',{'kind':'acceptance','title':'Synthetic musical cover','status':'running','progress':0})
    ctx = JobContext(studio.store,row['id'],threading.Event())
    started = time.perf_counter()
    media = studio.import_media(staging,'Synthetic speech with original instrumental backing',ctx)
    result = ext.convert({'media_id':media['id'],'voice_id':voice['id'],'mode':'cover','steps':20,'key':0,
        'auto_key':False,'similarity':.7,'vocal_db':0,'instrumental_db':-3,'training_id':None},ctx)
    measurements=[]
    for artifact in result['artifacts']:
        path=studio.media_path(artifact['id'])
        audio, rate=sf.read(path,always_2d=True)
        assert np.isfinite(audio).all() and len(audio)>sr*5
        assert np.max(np.abs(audio))<=.981
        assert sf.info(path).subtype=='PCM_24'
        if artifact['model_id'] in {'song-cover-master','song-cover-mix','demucs'}:
            assert audio.shape[1]==2
        assert studio.media_path(artifact['id'],'.flac').is_file()
        assert studio.media_path(artifact['id'],'.json').is_file()
        measurements.append({'id':artifact['id'],'kind':artifact['model_id'],'sample_rate':rate,'channels':audio.shape[1],
                             'duration':round(len(audio)/rate,3),'peak':float(np.max(np.abs(audio)))})
    assert len(measurements)==4
    studio.store.update('jobs',ctx.id,status='completed',progress=100,result=result)
    report={'status':'passed','fixture':'Synthetic Qwen speech plus project-composed stereo harmonic backing; not natural singing.',
        'scope':'Full-band stereo import -> Demucs -> F0 Seed-VC -> 4 finite 24-bit WAV/FLAC outputs with JSON metadata',
        'elapsed_seconds':round(time.perf_counter()-started,2),'outputs':measurements}
    (studio.settings.data_dir/'music-acceptance-report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)
