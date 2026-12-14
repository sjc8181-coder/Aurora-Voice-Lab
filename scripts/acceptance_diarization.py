from __future__ import annotations
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'packages'))
from aurora_studio.audio import ffmpeg
from aurora_studio.config import Settings
from aurora_studio.extensions import Extensions
from aurora_studio.jobs import JobContext
from aurora_studio.service import Studio


if __name__=='__main__':
    defaults=Settings.default()
    studio=Studio(Settings(defaults.data_dir/'acceptance-diarization',defaults.model_dir,defaults.web_dir),enable_queue=False)
    ext=Extensions(studio)
    sources=[]
    for name in ['speaker-a.wav','speaker-b.wav']:
        x,sr=sf.read(defaults.data_dir/'fixtures'/name,dtype='float32')
        if sr!=24000:
            import math
            g=math.gcd(sr,24000);x=resample_poly(x,24000//g,sr//g)
        sources.append(x)
    waveform=np.concatenate([sources[0],np.zeros(24000),sources[1],np.zeros(24000),sources[0],np.zeros(24000),sources[1]])
    audio=studio.settings.data_dir/'two-speakers.wav';sf.write(audio,waveform,24000)
    video=studio.settings.data_dir/'two-speakers.mp4'
    subprocess.run([ffmpeg(),'-nostdin','-v','error','-y','-f','lavfi','-i','color=c=0x192b25:s=640x360:r=10',
        '-i',str(audio),'-shortest','-c:v','libx264','-preset','ultrafast','-c:a','aac',str(video)],check=True)
    def context(title):
        job=studio.store.put('jobs',{'kind':'acceptance','title':title,'status':'running','progress':0})
        return JobContext(studio.store,job['id'],threading.Event())
    started=time.perf_counter();ctx=context('Video audio extraction')
    media=studio.import_media(video,'Synthetic two-speaker video',ctx)
    studio.store.update('jobs',ctx.id,status='completed',progress=100)
    ctx=context('Speaker diarization')
    result=ext.run('diarize',{'source':str(studio.media_path(media['id'])),'speakers':2},ctx,vc=True)
    assert len(result['speakers'])==2
    # Compare only the interior of known turns; the clustering window is 3 seconds.
    a_duration=len(sources[0])/24000;b_duration=len(sources[1])/24000
    turn_centers=[a_duration/2,a_duration+1+b_duration/2,
                  a_duration+b_duration+2+a_duration/2,
                  2*a_duration+b_duration+3+b_duration/2]
    labels=[next((s['speaker'] for s in result['segments'] if s['start']<=t<s['end']),None) for t in turn_centers]
    assert labels[0]==labels[2] and labels[1]==labels[3] and labels[0]!=labels[1], labels
    updated={**media['analysis'],'diarization':result};studio.store.update('media',media['id'],analysis=updated)
    voice=studio.create_voice({'name':'Selected synthetic speaker','media_id':media['id'],'start':1,'end':11,'language':'ko',
        'consent':True,'single_speaker':True,'model_training_allowed':True,'rights_note':'Project-generated Windows speech test fixture.'})
    ctx=context('Selected-speaker dataset')
    dataset=ext.create_dataset({'name':'Speaker A only','media_id':media['id'],'voice_id':voice['id'],'speaker':labels[0],
        'language':'ko','mode':'quick','quality_threshold':35,'single_speaker_confirmed':True},ctx)
    assert all(row['speaker']==labels[0] for row in dataset['segments'])
    report={'status':'passed','input':'Project-generated MP4 with alternating Microsoft Heami/Zira synthetic voices',
        'duration':media['analysis']['duration'],'known_turn_labels':labels,'dataset_segments':len(dataset['segments']),
        'selected_speaker':labels[0],'method':result['method'],'elapsed_seconds':round(time.perf_counter()-started,2),
        'limitation':'Non-overlapping synthetic speakers; real-world overlap and diarization accuracy require further evaluation.'}
    (defaults.data_dir/'diarization-acceptance-report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)
