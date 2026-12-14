from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'packages'))


def digest(path):
    result = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def pinned_file(repo, filename, model_dir):
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    revisions = json.loads((ROOT / 'configs/model-revisions.json').read_text())
    revision = revisions[repo]
    kwargs = {'repo_id': repo, 'filename': filename, 'revision': revision, 'cache_dir': str(model_dir / 'hf'), 'token': False}
    try:
        path = hf_hub_download(**kwargs, local_files_only=True)
    except LocalEntryNotFoundError:
        path = hf_hub_download(**kwargs)
    marker = model_dir / 'verified' / (hashlib.sha256((repo+revision+filename).encode()).hexdigest()+'.json')
    if not marker.exists():
        info = HfApi(token=False).model_info(repo, revision=revision, files_metadata=True)
        remote = next(f for f in info.siblings if f.rfilename == filename)
        value = digest(path)
        if remote.lfs and remote.lfs.sha256 != value:
            raise ValueError('Publisher model checksum mismatch.')
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({'repo': repo, 'revision': revision, 'file': filename, 'sha256': value}), encoding='utf-8')
    return path


def pinned_directory(repo, model_dir, patterns):
    from huggingface_hub import HfApi
    folder = model_dir / 'snapshots' / repo.replace('/', '--')
    marker = folder / '.complete'
    if marker.is_file():
        return str(folder)
    revisions = json.loads((ROOT / 'configs/model-revisions.json').read_text())
    import fnmatch
    metadata = HfApi(token=False).model_info(repo, revision=revisions[repo])
    for file in metadata.siblings:
        if any(fnmatch.fnmatch(file.rfilename, pattern) for pattern in patterns):
            source = pinned_file(repo, file.rfilename, model_dir)
            destination = folder / file.rfilename
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                try:
                    os.link(source, destination)
                except OSError:
                    import shutil
                    shutil.copy2(source, destination)
    marker.write_text(revisions[repo])
    return str(folder)


def prepare_seed(model_dir):
    sys.path.insert(0, str(ROOT / 'third_party/seed-vc'))
    os.chdir(ROOT / 'third_party/seed-vc')
    import inference
    import hf_utils
    os.environ['HF_HUB_CACHE'] = str(model_dir / 'hf')
    import torch
    torch.set_num_threads(3)
    torch.hub.set_dir(str(model_dir / 'torch'))
    def download(repo_id, model_filename='pytorch_model.bin', config_filename=None):
        model = pinned_file(repo_id, model_filename, model_dir)
        return (model, pinned_file(repo_id, config_filename, model_dir)) if config_filename else model
    hf_utils.load_custom_model_from_hf = download
    inference.load_custom_model_from_hf = download
    from modules.bigvgan import bigvgan
    original_vocoder = bigvgan.BigVGAN.from_pretrained
    def vocoder(repo, **kwargs):
        return original_vocoder(pinned_directory(repo, model_dir, ['config.json', '*.json', 'bigvgan_generator.pt']), **kwargs)
    bigvgan.BigVGAN.from_pretrained = vocoder
    from transformers import WhisperModel, AutoFeatureExtractor
    original_whisper, original_features = WhisperModel.from_pretrained, AutoFeatureExtractor.from_pretrained
    def whisper(repo, **kwargs):
        return original_whisper(pinned_directory(repo, model_dir, ['*.json', 'model.safetensors']), **kwargs)
    def features(repo, **kwargs):
        return original_features(pinned_directory(repo, model_dir, ['*.json', 'model.safetensors']), **kwargs)
    WhisperModel.from_pretrained, AutoFeatureExtractor.from_pretrained = whisper, features
    return inference


def analyze_audio(body):
    import numpy as np
    import librosa
    from faster_whisper import WhisperModel
    model_dir = Path(body['model_dir'])
    asr_path = pinned_directory('Systran/faster-whisper-small', model_dir,
                                ['config.json', 'model.bin', 'tokenizer.json', 'vocabulary.txt'])
    model = WhisperModel(asr_path, device='cpu', compute_type='int8', cpu_threads=3, local_files_only=True)
    segments, info = model.transcribe(body['source'], language=body['language'], vad_filter=True,
                                      word_timestamps=True, beam_size=5, condition_on_previous_text=False)
    rows = [{'start': s.start, 'end': s.end, 'text': s.text.strip(), 'avg_logprob': s.avg_logprob,
             'words': [{'start': w.start, 'end': w.end, 'word': w.word, 'probability': w.probability} for w in (s.words or [])]}
            for s in segments]
    del model
    gc.collect()
    x, sr = librosa.load(body['source'], sr=16000)
    # Full-length frame-wise F0. Energy gating suppresses silence, but this is not phoneme alignment.
    f0 = librosa.yin(x, fmin=60, fmax=1100, sr=sr, frame_length=1024, hop_length=320)
    energy = librosa.feature.rms(y=x, frame_length=1024, hop_length=320)[0]
    voiced = energy > max(.004, float(np.percentile(energy, 90)) * .08)
    f0[~voiced] = 0
    values = f0[f0>0]
    stride = max(1, len(f0)//1500)
    return {'transcript': ' '.join(r['text'] for r in rows), 'transcript_segments': rows,
            'asr_model': 'Systran/faster-whisper-small', 'language_probability': info.language_probability,
            'pitch': {'method': 'YIN with energy gate', 'mean_hz': float(np.mean(values)) if len(values) else None,
                      'p05_hz': float(np.percentile(values,5)) if len(values) else None,
                      'p95_hz': float(np.percentile(values,95)) if len(values) else None,
                      'contour': [[round(i*.02,2),round(float(f0[i]),1)] for i in range(0,len(f0),stride)]}}


def diarize(body):
    import numpy as np
    import librosa
    from resemblyzer import VoiceEncoder
    from sklearn.cluster import AgglomerativeClustering
    x, sr = librosa.load(body['source'], sr=16000)
    encoder = VoiceEncoder(device='cpu', verbose=False)
    windows, embeddings = [], []
    for start in range(0, len(x)-int(sr*1.5), int(sr*1.5)):
        clip = x[start:min(len(x),start+sr*3)]
        if float(np.sqrt(np.mean(clip*clip))) < .004:
            continue
        embedding = encoder.embed_utterance(clip)
        embeddings.append(embedding)
        windows.append({'start': start/sr, 'end': min(len(x)/sr, start/sr+1.5)})
    if len(windows) < body['speakers']:
        raise ValueError('Not enough voiced windows for the requested speaker count.')
    labels = AgglomerativeClustering(n_clusters=body['speakers'], metric='cosine', linkage='average').fit_predict(np.stack(embeddings))
    # Stable labels in first-appearance order; labels do not identify real people.
    mapping, rows = {}, []
    for region, label in zip(windows, labels):
        label = int(label)
        mapping.setdefault(label, f'speaker_{len(mapping)+1:02d}')
        speaker = mapping[label]
        if rows and rows[-1]['speaker'] == speaker and abs(rows[-1]['end']-region['start']) < .05:
            rows[-1]['end'] = region['end']
        else:
            rows.append({**region, 'speaker': speaker})
    if rows:
        rows[-1]['end'] = min(len(x)/sr, rows[-1]['end']+1.5)
    return {'segments': rows, 'speakers': list(mapping.values()),
            'method': 'Resemblyzer embeddings / cosine agglomerative clustering / 1.5s resolution',
            'overlap_supported': False, 'requires_user_confirmation': True}


def separate(body):
    import numpy as np
    import soundfile as sf
    import torch
    import librosa
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    torch.hub.set_dir(str(Path(body['model_dir']) / 'torch'))
    torch.set_num_threads(3)
    model = get_model('htdemucs')
    from aurora_studio.device import select_device
    device = select_device(Path(body['data_dir']))
    model.to(device).eval()
    x, sr = librosa.load(body['source'], sr=model.samplerate, mono=False)
    if x.ndim == 1:
        x = np.stack([x,x])
    mixture = torch.from_numpy(x).to(device)
    ref = mixture.mean(0)
    mean, std = ref.mean(), ref.std().clamp_min(1e-6)
    with torch.inference_mode():
        output = apply_model(model, ((mixture-mean)/std)[None], shifts=0, split=True, overlap=.25,
                             progress=False, device=device, segment=5)[0]
    output = output*std + mean/len(model.sources)
    vocals = output[model.sources.index('vocals')].cpu().numpy().T
    accompaniment = output[[i for i,s in enumerate(model.sources) if s!='vocals']].sum(0).cpu().numpy().T
    folder = Path(body['output'])
    folder.mkdir(parents=True, exist_ok=True)
    sf.write(folder/'vocals.wav', vocals, sr, subtype='FLOAT')
    sf.write(folder/'instrumental.wav', accompaniment, sr, subtype='FLOAT')
    return {'vocals': str(folder/'vocals.wav'), 'instrumental': str(folder/'instrumental.wav')}


def convert(body):
    import numpy as np
    import soundfile as sf
    import librosa
    import torch
    inference = prepare_seed(Path(body['model_dir']))
    from aurora_studio.device import select_device
    inference.device = torch.device(select_device(Path(body['data_dir'])))
    torch.manual_seed(body.get('seed', 42))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(body.get('seed', 42))
    if body.get('baseline_config'):
        import yaml
        baseline = yaml.safe_load(Path(body['baseline_config']).read_text(encoding='utf-8'))
        if not baseline.get('pretrained_model'):
            raise ValueError('The training configuration does not identify a pretrained baseline.')
        body['checkpoint'] = pinned_file('Plachta/Seed-VC', baseline['pretrained_model'], Path(body['model_dir']))
        body['config'] = body['baseline_config']
    key = body['key']
    if body['auto_key']:
        medians=[]
        for path in (body['source'], body['reference']):
            x,sr=librosa.load(path,sr=16000,duration=30)
            f=librosa.yin(x,fmin=65,fmax=1000,sr=sr)
            e=librosa.feature.rms(y=x)[0]
            values=f[e>max(.005,float(np.percentile(e,90))*.1)]
            medians.append(float(np.median(values)) if len(values) else 0)
        if all(medians):
            key=int(np.clip(round(12*np.log2(medians[1]/medians[0])), -12,12))
    args=argparse.Namespace(source=body['source'],target=body['reference'],output=body['output'],
        diffusion_steps=body['steps'],length_adjust=1.0,inference_cfg_rate=body['cfg'],f0_condition=body['singing'],
        auto_f0_adjust=False,semi_tone_shift=key,checkpoint=body.get('checkpoint'),config=body.get('config'),fp16=True)
    # torchaudio 2.8 save backends vary on Windows; SoundFile handles local WAV output consistently.
    import torchaudio
    def save(path, tensor, sample_rate, **kwargs):
        sf.write(path, tensor.detach().cpu().numpy().T, sample_rate, subtype='PCM_24')
    torchaudio.save=save
    inference.main(args)
    outputs=list(Path(body['output']).glob('*.wav'))
    if len(outputs)!=1:
        raise ValueError('Expected exactly one converted audio output.')
    return {'path':str(outputs[0]),'key':key}


def main():
    body=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    try:
        started = time.perf_counter()
        if body['operation'] in {'convert','separate','train'}:
            import torch
            from aurora_studio.device import select_device, record_device
            from aurora_studio.store import Store
            device = select_device(Path(body['data_dir']), require_cuda=body['operation']=='train')
            record_device(Store(Path(body['data_dir'])/'studio.sqlite3'), body['job_id'], device, body['operation'])
            if device.startswith('cuda'):
                torch.cuda.reset_peak_memory_stats()
        if body['operation']=='analyze': result=analyze_audio(body)
        elif body['operation']=='diarize': result=diarize(body)
        elif body['operation']=='separate': result=separate(body)
        elif body['operation']=='convert': result=convert(body)
        elif body['operation']=='train':
            from seed_training import train
            result=train(body, prepare_seed)
        else: raise ValueError('Unsupported worker operation.')
        if body['operation'] in {'convert','separate','train'}:
            result.update(device=device, gpu_name=torch.cuda.get_device_name(0) if device.startswith('cuda') else None,
                          gpu_peak_gb=round(torch.cuda.max_memory_allocated()/1024**3,3) if device.startswith('cuda') else None,
                          elapsed_seconds=round(time.perf_counter()-started,3))
        Path(body['result_path']).write_text(json.dumps(result,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        return 0
    except Exception as exc:
        message=str(exc)[:350] if isinstance(exc,(ValueError,FileNotFoundError)) else f'{type(exc).__name__}: extension processing failed.'
        if 'out of memory' in str(exc).lower() or '1455' in str(exc): message='Memory is exhausted. Close other large applications and retry with a shorter file.'
        locations=[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(exc.__traceback__)]
        Path(body['error_path']).write_text(json.dumps({'type':type(exc).__name__,'message':message,'locations':locations},indent=2),encoding='utf-8')
        return 1


if __name__=='__main__':
    sys.exit(main())
