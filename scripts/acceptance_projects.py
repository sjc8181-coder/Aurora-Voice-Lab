"""Real CUDA training, resume, cumulative warm start, comparison and export acceptance."""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'packages'))
from aurora_studio.config import Settings
from aurora_studio.device import check_runtimes, set_preference, write_json
from aurora_studio.extensions import Extensions
from aurora_studio.jobs import JobContext
from aurora_studio.projects import Projects
from aurora_studio.service import Studio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--models', required=True)
    parser.add_argument('--report', required=True)
    args = parser.parse_args()
    studio = Studio(Settings(Path(args.data), Path(args.models), ROOT/'apps/web/dist'), enable_queue=False)
    ext = Extensions(studio)
    projects = Projects(studio, ext)
    started = time.perf_counter()

    def context(title):
        print(json.dumps({'stage': title, 'elapsed':round(time.perf_counter()-started,1)}), flush=True)
        job = studio.store.put('jobs', {'kind':'project_acceptance', 'title':title, 'status':'running', 'progress':0})
        return JobContext(studio.store, job['id'], threading.Event())

    def done(ctx, result):
        studio.store.update('jobs', ctx.id, status='completed', progress=100)
        return result

    set_preference(studio.settings.data_dir, 'cuda')
    ctx = context('Checking both CUDA runtimes')
    diagnostics = done(ctx, check_runtimes(studio.settings.data_dir, ext.vc_python, ctx))
    assert diagnostics['ready'], diagnostics
    fixture = ROOT/'data/fixtures/training-source.wav'
    with sf.SoundFile(fixture) as handle:
        sr = handle.samplerate
        first = handle.read(sr*60, dtype='float32')
        handle.seek(sr*180)
        second = handle.read(sr*45, dtype='float32')
    assert len(first) == sr*60 and len(second) == sr*45
    source = studio.settings.data_dir/'first.wav'
    sf.write(source, first, sr)
    ctx = context('Import first synthetic recording')
    media = done(ctx, studio.import_media(source, 'Synthetic Korean recording 1', ctx))
    voice = studio.create_voice({'name':'GPU project acceptance synthetic voice', 'media_id':media['id'],
        'start':0, 'end':10, 'language':'ko', 'consent':True, 'single_speaker':True,
        'rights_note':'Locally generated synthetic speech, no human recording.', 'model_training_allowed':True})
    project = projects.create({'name':'GPU cumulative acceptance', 'voice_id':voice['id']})
    add = {'sources':[{'media_id':media['id'], 'speaker':None}], 'quality_threshold':40, 'single_speaker_confirmed':True}
    ctx = context('Prepare first project data revision')
    data1 = done(ctx, projects.add(project['id'], add, ctx))
    assert data1['project']['stats']['ready'], data1
    request = {'mode':'voice', 'steps':2, 'learning_rate':.00001, 'save_every':1,
               'seed':42, 'warm_start_id':None, 'augment':True}
    ctx = context('Real GPU fine-tuning with training-only augmentation')
    run1 = done(ctx, projects.train(project['id'], request, ctx))
    assert run1['step'] == 2 and run1['device'].startswith('cuda') and run1['augmented_segments'] > 0
    ctx = context('Full optimizer and RNG resume')
    resumed = done(ctx, ext.train({'name':run1['name'], 'dataset_id':run1['dataset_id'],
        'mode':'voice', 'steps':3, 'learning_rate':.00001, 'save_every':1, 'seed':42,
        'resume_id':run1['id'], 'augment':False}, ctx))
    assert resumed['step'] == 3 and resumed['training_controls']['augment'] is True
    assert resumed['created_at'] == run1['created_at'] and resumed['project_id'] == project['id']
    source = studio.settings.data_dir/'second.wav'
    sf.write(source, second, sr)
    ctx = context('Import additional synthetic recording')
    media2 = done(ctx, studio.import_media(source, 'Synthetic Korean recording 2', ctx))
    ctx = context('Add new recording to same project')
    data2 = done(ctx, projects.add(project['id'], {**add,'sources':[{'media_id':media2['id'],'speaker':None}]}, ctx))
    assert data2['project']['stats']['recordings'] == 2 and data2['project']['stats']['pending_seconds'] > 0
    assert data2['project']['revision'] == 2
    ctx = context('Warm-start GPU training on cumulative new revision')
    run2 = done(ctx, projects.train(project['id'], {**request,'warm_start_id':run1['id'],'augment':False}, ctx))
    assert run2['id'] != run1['id'] and run2['warm_start_id'] == run1['id'] and run2['step'] == 2
    assert run2['project_revision'] == 2 and studio.store.get('training', run1['id'])['step'] == 3
    first_manifest = studio.store.get('datasets',run1['dataset_id'])
    second_manifest = studio.store.get('datasets',run2['dataset_id'])
    membership = {r['sha256']:r['split'] for r in second_manifest['segments']}
    assert all(membership[r['sha256']]==r['split'] for r in first_manifest['segments'])
    ctx = context('Generate real held-out before and after audio')
    comparison = done(ctx, projects.compare(project['id'], run2['id'], ctx))
    assert comparison['comparison']['quality_improved'] is None
    for output in comparison['artifacts']:
        samples, sample_rate = sf.read(studio.media_path(output['id']))
        assert len(samples) > sample_rate and np.isfinite(samples).all() and np.abs(samples).max() <= .981
        assert output['metrics']['device'].startswith('cuda')
        assert studio.media_path(output['id'],'.flac').is_file()
    ctx = context('Export trained model bundle')
    exported = done(ctx, projects.export(project['id'], run2['id'], ctx))
    with zipfile.ZipFile(projects.export_path(project['id'], exported['export_id'])) as archive:
        assert archive.testzip() is None
        assert {'voice-model.pth','config.yaml','model-info.json'}.issubset(archive.namelist())
    final = projects.summary(project['id'])
    assert final['stats']['pending_seconds'] == 0
    report = {'status':'passed','version':'0.3.0','data_directory':str(studio.settings.data_dir),
        'diagnostics':diagnostics,'project_id':project['id'],'voice_id':voice['id'],
        'recordings':2,'first_steps':2,'resumed_steps':3,'warm_start_steps':2,
        'run_ids':[run1['id'],run2['id']], 'first_loss_history':resumed['loss_history'],
        'warm_start_loss_history':run2['loss_history'], 'gpu_peak_gb':run2['gpu_peak_gb'],
        'stable_holdout_verified':True,'parent_checkpoint_retained':True,'augmentation_verified':True,
        'comparison_ids':[r['id'] for r in comparison['artifacts']], 'export_id':exported['export_id'],
        'final_stats':final['stats'],'elapsed_seconds':round(time.perf_counter()-started,2),
        'limitations':'Short synthetic execution test. Does not establish convergence or perceptual voice improvement.'}
    write_json(Path(args.report),report)
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
