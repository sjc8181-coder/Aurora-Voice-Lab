"""Seed-VC fine-tuning with resumable optimizer, scheduler and random state."""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path


def train(body, prepare_seed):
    import numpy as np
    import torch
    import yaml
    from aurora_studio.store import Store
    from aurora_studio.audio import sha256
    from aurora_studio.device import select_device, record_device, write_json
    device = select_device(Path(body['data_dir']), require_cuda=True)
    store = Store(Path(body['data_dir'])/'studio.sqlite3')
    record_device(store, body['job_id'], device, 'training')
    root = Path(__file__).resolve().parents[1]
    model_dir = Path(body['model_dir'])
    prepare_seed(model_dir)
    from train import Trainer
    from data.ft_dataset import collate

    if not torch.cuda.is_available():
        raise ValueError('Fine-tuning requires a CUDA GPU in this release.')
    torch.set_num_threads(3)
    folder = Path(body['folder'])
    dataset_dir = Path(body['dataset'])
    manifest = json.loads((dataset_dir/'manifest.json').read_text(encoding='utf-8'))
    config_name = 'config_dit_mel_seed_uvit_whisper_base_f0_44k.yml' if body['mode']=='singing' else 'config_dit_mel_seed_uvit_whisper_small_wavenet.yml'
    config_path = folder/'config.yaml'
    if not config_path.exists():
        config = yaml.safe_load((root/'third_party/seed-vc/configs/presets'/config_name).read_text())
        config['log_dir'] = str(folder/'upstream')
        config['batch_size'] = 1
        config['loss_params']['base_lr'] = body['learning_rate']
        config_path.write_text(yaml.safe_dump(config), encoding='utf-8')
    train_folder = folder/'training_audio'
    train_folder.mkdir(exist_ok=True)
    rows = manifest['segments']
    # Keep a held-out segment out of training, even for the smallest allowed dataset.
    if all('split' in row for row in rows):
        train_rows = [row for row in rows if row['split'] == 'train']
        validation_rows = [row for row in rows if row['split'] == 'validation']
    else:
        train_rows, validation_rows = rows[:-max(1,len(rows)//10)], rows[-max(1,len(rows)//10):]
    if not train_rows or not validation_rows:
        raise ValueError('Separate training and held-out segments are required.')
    manifest_hash = sha256(dataset_dir/'manifest.json')
    import os, shutil
    for row in train_rows:
        destination = train_folder/row['audio']
        if not destination.exists():
            try: os.link(dataset_dir/row['audio'],destination)
            except OSError: shutil.copy2(dataset_dir/row['audio'],destination)
        if body.get('augment', False):
            import soundfile as sf
            augmented = train_folder / (destination.stem + '_gain.wav')
            if not augmented.exists():
                samples, sample_rate = sf.read(destination, dtype='float32')
                rng = np.random.default_rng(body['seed'] + int(row['sha256'][:8], 16))
                # Conservative gain/noise variants; no pitch, duration or speaker change.
                samples = samples * rng.uniform(.8, 1.1)
                samples += rng.normal(0, .00003, samples.shape).astype(np.float32)
                samples *= min(1., .98 / max(float(np.abs(samples).max()), .00001))
                from aurora_studio.resources import write_audio_atomic
                write_audio_atomic(augmented, samples, sample_rate, 'PCM_16')
    (folder/'dataset_manifest.json').write_text(json.dumps({'training':train_rows,'validation':validation_rows,
        'source_manifest_sha256':manifest_hash,'augmentation':body.get('augment',False),
        'augmentation_training_only':True},ensure_ascii=False,indent=2),encoding='utf-8')
    (folder/'environment.json').write_text(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,
        'gpu':torch.cuda.get_device_name(),'device':device,'seed':body['seed'],'precision':'float32','batch_size':1,
        'warm_start_id':body.get('warm_start_id'),'augmentation':body.get('augment',False)},indent=2),encoding='utf-8')
    random.seed(body['seed']);np.random.seed(body['seed']);torch.manual_seed(body['seed']);torch.cuda.manual_seed_all(body['seed'])
    trainer=Trainer(config_path=str(config_path),pretrained_ckpt_path=None,data_dir=str(train_folder),
        run_name='training',batch_size=1,num_workers=0,steps=body['steps'],save_interval=body['save_every'],
        max_epochs=10000,device='cuda:0')
    # Upstream Trainer hardcodes 1e-5; bind the requested rate before restoring state.
    from optimizers import build_optimizer
    trainer.optimizer = build_optimizer({key: trainer.model[key] for key in trainer.model},
                                        lr=float(body['learning_rate']))
    dataset=trainer.train_dataloader.dataset
    checkpoint=folder/'checkpoint.pth'
    step,epoch,position,order=0,0,0,list(range(len(dataset)))
    losses=[]
    if checkpoint.is_file():
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if state.get('data_manifest_sha256', manifest_hash) != manifest_hash:
            raise ValueError('The dataset changed after checkpointing. Start a new project training revision.')
        if state.get('augmentation', False) != body.get('augment', False):
            raise ValueError('Resume requires the original augmentation settings.')
        for key in trainer.model: trainer.model[key].load_state_dict(state['net'][key])
        trainer.optimizer.load_state_dict(state['optimizer'])
        trainer.optimizer.load_scheduler_state_dict(state['scheduler'])
        step,epoch,position,order=state['iters'],state['epoch'],state['position'],state['order']
        random.setstate(state['python_rng'])
        ns=state['numpy_rng'];np.random.set_state((ns[0],np.array(ns[1],dtype=np.uint32),ns[2],ns[3],ns[4]))
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        losses=state.get('losses',[])
        del state
    else:
        if body.get('warm_start_checkpoint'):
            state = torch.load(body['warm_start_checkpoint'], map_location='cpu', weights_only=True)
            for key in trainer.model:
                trainer.model[key].load_state_dict(state['net'][key], strict=True)
            del state
        random.shuffle(order)
    for network in trainer.model.values(): network.train()
    store=Store(Path(body['data_dir'])/'studio.sqlite3')
    started=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    def save():
        ns=np.random.get_state()
        state={'net':{key:trainer.model[key].state_dict() for key in trainer.model},
               'optimizer':trainer.optimizer.state_dict(),'scheduler':trainer.optimizer.scheduler_state_dict(),
               'iters':step,'epoch':epoch,'position':position,'order':order,'python_rng':random.getstate(),
               'numpy_rng':(ns[0],ns[1].tolist(),ns[2],ns[3],ns[4]),'torch_rng':torch.get_rng_state(),
               'cuda_rng':torch.cuda.get_rng_state_all(),'scaler':None,'losses':losses,
               'config':yaml.safe_load(config_path.read_text()),'seed':body['seed'],
               'data_manifest_sha256':manifest_hash,'augmentation':body.get('augment',False),
               'warm_start_id':body.get('warm_start_id')}
        temporary=folder/'checkpoint.tmp'
        torch.save(state,temporary)
        temporary.replace(checkpoint)
        inference_temp=folder/'voice-model.tmp'
        torch.save({'net':state['net'],'iters':step,'epoch':epoch},inference_temp)
        inference_temp.replace(folder/'voice-model.pth')
        store.update('training', body['run_id'], checkpoint_step=step, checkpoint_saved_at=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat())

    stopped=False
    while step<body['steps']:
        if (folder/'stop').exists():
            stopped=True;break
        if position>=len(order):
            epoch+=1;position=0;random.shuffle(order)
        batch=collate([dataset[order[position]]])
        batch=[tensor.to('cuda') for tensor in batch]
        loss=float(trainer.train_one_step(batch))
        if not math.isfinite(loss):
            raise ValueError('Training loss became non-finite. Lower the learning rate and inspect the dataset.')
        step+=1;position+=1
        losses.append({'step':step,'loss':round(loss,6),'epoch':epoch})
        if step % body['save_every']==0:
            save()
        metrics={'step':step,'epoch':epoch,'loss':loss,'loss_history':losses[-2000:],
                 'device':device,'gpu_name':torch.cuda.get_device_name(),
                 'training_segments':len(train_rows),'validation_segments':len(validation_rows),
                 'augmented_segments':len(train_rows) if body.get('augment',False) else 0,
                 'gpu_peak_gb':round(torch.cuda.max_memory_allocated()/1024**3,3),
                 'elapsed_seconds':round(time.perf_counter()-started,2)}
        write_json(folder/'metrics.json', metrics)
        store.update('training',body['run_id'],**metrics)
        store.update('jobs',body['job_id'],progress=min(97,10+int(step/body['steps']*85)),phase=f'training:{step}/{body["steps"]}')
    save()
    return {'status':'stopped' if stopped else 'completed','step':step,'epoch':epoch,
            'device':device,'gpu_name':torch.cuda.get_device_name(),
            'gpu_peak_gb':round(torch.cuda.max_memory_allocated()/1024**3,3),
            'training_segments':len(train_rows), 'augmented_segments':len(train_rows) if body.get('augment',False) else 0,
            'checkpoint_sha256':sha256(folder/'voice-model.pth'),'loss_history':losses[-2000:],
            'validation_segments':len(validation_rows),'validation_audio':str(dataset_dir/validation_rows[0]['audio']),
            'quality_validation':'Held-out audio reserved. Listening and inference evaluation still required.',
            'elapsed_seconds':round(time.perf_counter()-started,2)}
