from __future__ import annotations
import json
import shutil
import sys
import threading
import time
from pathlib import Path
import soundfile as sf

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'packages'))
from aurora_studio.config import Settings
from aurora_studio.extensions import Extensions
from aurora_studio.jobs import JobContext
from aurora_studio.service import Studio


if __name__=='__main__':
    defaults=Settings.default()
    studio=Studio(Settings(defaults.data_dir/'acceptance',defaults.model_dir,defaults.web_dir),enable_queue=False)
    ext=Extensions(studio)
    fixture=defaults.data_dir/'fixtures/training-source.wav'
    waveform,sr=sf.read(fixture,dtype='float32',frames=600*22050)
    # Native SAPI sample rates can differ; select exactly ten minutes using the actual sample rate.
    with sf.SoundFile(fixture) as f: waveform=f.read(min(len(f),f.samplerate*600),dtype='float32');sr=f.samplerate
    if len(waveform)/sr<600: raise RuntimeError('A full ten-minute input is required.')
    source=studio.settings.data_dir/'case-b.wav';sf.write(source,waveform[:600*sr],sr)
    def context(title):
        row=studio.store.put('jobs',{'kind':'acceptance','title':title,'status':'running','progress':0})
        return JobContext(studio.store,row['id'],threading.Event())
    started=time.perf_counter()
    ctx=context('10-minute ingestion')
    media=studio.import_media(source,'Ten-minute synthetic training fixture',ctx)
    studio.store.update('jobs',ctx.id,status='completed',progress=100)
    voice=studio.create_voice({'name':'Synthetic training acceptance voice','media_id':media['id'],'start':0,'end':10,
        'language':'ko','consent':True,'single_speaker':True,'rights_note':'Locally generated Microsoft Heami synthetic speech; no real person.',
        'model_training_allowed':True})
    ctx=context('Dataset build')
    dataset=ext.create_dataset({'name':'Ten-minute synthetic training set','media_id':media['id'],'voice_id':voice['id'],
        'language':'ko','mode':'quick','speaker':None,'quality_threshold':40,'single_speaker_confirmed':True},ctx)
    studio.store.update('jobs',ctx.id,status='completed',progress=100)
    print(json.dumps({'stage':'dataset','input_seconds':media['analysis']['duration'],'accepted_seconds':dataset['duration'],
        'segments':len(dataset['segments']),'rejected':len(dataset['rejected'])}),flush=True)
    ctx=context('Fine-tuning')
    request={'name':'Seed-VC acceptance run','dataset_id':dataset['id'],'mode':'voice','steps':2,'learning_rate':.00001,
        'save_every':1,'seed':42,'resume_id':None}
    run=ext.train(request,ctx)
    studio.store.update('jobs',ctx.id,status='completed',progress=100)
    print(json.dumps({'stage':'training','run_id':run['id'],'step':run['step']}),flush=True)
    ctx=context('Checkpoint resume')
    resumed=ext.train({**request,'steps':3,'resume_id':run['id']},ctx)
    studio.store.update('jobs',ctx.id,status='completed',progress=100)
    assert resumed['step']==3 and len(resumed['loss_history'])==3
    heldout=studio.settings.data_dir/'heldout.wav';shutil.copy2(resumed['validation_audio'],heldout)
    ctx=context('Held-out ingestion');test_media=studio.import_media(heldout,'Held-out inference fixture',ctx)
    studio.store.update('jobs',ctx.id,status='completed',progress=100)
    ctx=context('Trained checkpoint inference')
    converted=ext.convert({'media_id':test_media['id'],'voice_id':voice['id'],'mode':'voice','steps':8,'key':0,
        'auto_key':False,'similarity':.7,'vocal_db':0,'instrumental_db':-3,'training_id':run['id']},ctx)
    studio.store.update('jobs',ctx.id,status='completed',progress=100)
    report={'status':'passed','scope':'10-minute ingestion, Seed-VC parameter fine-tuning, full-state resume, held-out checkpoint inference',
        'quality_caveat':'Three training steps verify execution and resume, not training convergence or improved voice quality.',
        'input_seconds':600,'dataset':dataset['id'],'accepted_seconds':dataset['duration'],'training':run['id'],
        'loss_history':resumed['loss_history'],'checkpoint_sha256':resumed['checkpoint_sha256'],
        'inference_outputs':[r['id'] for r in converted['artifacts']],'elapsed_seconds':round(time.perf_counter()-started,2)}
    (defaults.data_dir/'training-acceptance-report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)
