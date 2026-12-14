from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np
import soundfile as sf

from .audio import analyze, master_vocal, process_audio, sha256
from .jobs import JobContext
from .store import new_id, utcnow, valid_id
from .evaluation import intelligibility
from .resources import require_space, write_audio_atomic

if TYPE_CHECKING:
    from .service import Studio


class Extensions:
    def __init__(self, studio: Studio):
        self.studio = studio
        self.root = Path(__file__).resolve().parents[2]
        self.vc_python = Path(os.environ.get('AURORA_VC_PYTHON', self.root / '.venv-vc' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')))

    def available(self) -> bool:
        return self.vc_python.is_file() and (self.root / 'third_party/seed-vc/inference.py').is_file()

    def run(self, operation: str, payload: dict[str, Any], ctx: JobContext, vc: bool = False) -> dict[str, Any]:
        from .pipeline import run_stage_worker
        return run_stage_worker(self, operation, payload, ctx, vc=vc)

    def _run_worker(self, operation: str, payload: dict[str, Any], ctx: JobContext, vc: bool = False) -> dict[str, Any]:
        if vc and not self.available():
            raise ValueError('Install the conversion runtime using the desktop launcher first.')
        directory = self.studio.settings.data_dir / 'jobs' / ctx.id
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (operation + '-request.json')
        output = directory / (operation + '-result.json')
        error = directory / (operation + '-error.json')
        payload = {**payload, 'data_dir': str(self.studio.settings.data_dir),
                   'model_dir': str(self.studio.settings.model_dir), 'job_id': ctx.id,
                   'operation': operation, 'result_path': str(output), 'error_path': str(error)}
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
        env = dict(os.environ)
        env['PYTHONPATH'] = str(self.root / 'packages')
        env['PYTHONIOENCODING'] = 'utf-8'
        env['PYTHONUTF8'] = '1'
        env['HF_HUB_DISABLE_TELEMETRY'] = '1'
        env['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
        python = self.vc_python if vc else Path(sys.executable)
        process = subprocess.Popen([str(python), str(self.root / 'scripts/extension_worker.py'), str(path)], env=env,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            start = time.monotonic()
            while process.poll() is None:
                ctx.check()
                if operation != 'train' and time.monotonic() - start > 7200:
                    raise ValueError('Processing exceeded two hours. Try a shorter source file.')
                time.sleep(0.25)
            ctx.check()
            if process.returncode or not output.is_file():
                if error.is_file():
                    raise ValueError(json.loads(error.read_text(encoding='utf-8'))['message'])
                raise ValueError('The processing worker stopped unexpectedly. Check available memory and retry.')
            return json.loads(output.read_text(encoding='utf-8'))
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            path.unlink(missing_ok=True)

    def analyze_media(self, media_id: str, language: str, speakers: int, ctx: JobContext) -> dict[str, Any]:
        media = self.studio.store.get('media', media_id)
        payload = {'source': str(self.studio.media_path(media_id)), 'language': language}
        ctx.progress(5, 'transcribing')
        features = self.run('analyze', payload, ctx)
        if speakers > 1:
            ctx.progress(65, 'diarizing')
            features['diarization'] = self.run('diarize', {**payload, 'speakers': speakers}, ctx, vc=True)
        analysis = {**media['analysis'], **features}
        return self.studio.store.update('media', media_id, analysis=analysis)

    def create_dataset(self, body: dict[str, Any], ctx: JobContext) -> dict[str, Any]:
        media = self.studio.store.get('media', body['media_id'])
        voice = self.studio.get_voice_for_use(body['voice_id'])
        if not voice.get('model_training_allowed'):
            raise ValueError('Training permission is required for this voice.')
        if not body.get('single_speaker_confirmed'):
            raise ValueError('Confirm that all selected dataset segments contain the authorized speaker.')
        speaker = body.get('speaker')
        analysis = media['analysis']
        if analysis.get('diarization'):
            if speaker is None:
                raise ValueError('Choose a speaker from the diarization result.')
            ranges = [x for x in analysis['diarization']['segments'] if x['speaker'] == speaker]
        else:
            ranges = analysis['segments']
        if not ranges:
            raise ValueError('No usable speaker segments were found.')
        require_space(self.studio.settings.data_dir, int(media['analysis']['duration']*24000*4))
        identifier = new_id()
        folder = self.studio.settings.data_dir / 'datasets' / identifier
        folder.mkdir(parents=True, exist_ok=True)
        source, sr = sf.read(self.studio.media_path(media['id']), dtype='float32')
        segments, rejected, hashes = [], [], set()
        candidate = 0
        for region in ranges:
            cursor, end = region['start'], region['end']
            while cursor < end:
                ctx.check()
                finish = min(cursor + 8, end)
                if finish - cursor < 1:
                    break
                samples = source[round(cursor*sr):round(finish*sr)]
                clip = folder / f'segment_{candidate:05d}.wav'
                candidate += 1
                write_audio_atomic(clip, samples, sr, subtype='PCM_16')
                metrics = analyze(clip)
                digest = sha256(clip)
                if metrics['signal_score'] < body['quality_threshold'] or digest in hashes:
                    rejected.append({'start': cursor, 'end': finish, 'reason': 'duplicate' if digest in hashes else 'signal_quality'})
                    clip.unlink()
                else:
                    hashes.add(digest)
                    transcript = ' '.join(row['text'] for row in analysis.get('transcript_segments', [])
                                          if row['start'] >= cursor and row['end'] <= finish)
                    segments.append({'audio': clip.name, 'start': cursor, 'end': finish, 'speaker': speaker or 'speaker_01',
                                     'text': transcript, 'language': body['language'], 'sha256': digest,
                                     'signal_score': metrics['signal_score']})
                cursor = finish
        if not segments:
            raise ValueError('No segments passed the quality threshold. Use a cleaner recording or adjust the threshold.')
        self.studio.get_voice_for_use(voice['id'])
        manifest = {'id': identifier, 'voice_id': voice['id'], 'source_media_id': media['id'],
                    'name': body['name'], 'created_at': utcnow(), 'segments': segments, 'rejected': rejected,
                    'duration': round(sum(s['end'] - s['start'] for s in segments), 3),
                    'mode': body['mode'], 'quality_threshold': body['quality_threshold'],
                    'speaker_confirmed_by_user': True, 'source_sha256': media['sha256'],
                    'selected_speaker': speaker}
        (folder / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        return self.studio.store.put('datasets', manifest)

    def evaluate_result(self, identifier: str, ctx: JobContext) -> dict[str, Any]:
        result = self.studio.store.get('results', identifier)
        if not result['model_id'].startswith('qwen-'):
            raise ValueError('Text intelligibility evaluation is currently available for TTS results.')
        language = result['provenance']['controls']['language']
        ctx.progress(5, 'transcribing')
        output = self.run('analyze', {'source': str(self.studio.media_path(identifier)), 'language': language}, ctx)
        score = intelligibility(result.get('normalized_text', result['text']), output['transcript'])
        metrics = {**result['metrics'], **score}
        updated = self.studio.store.update('results', identifier, metrics=metrics, recognized_text=output['transcript'])
        metadata_path = self.studio.media_path(identifier, '.json')
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        metadata['metrics'] = metrics
        metadata['recognized_text'] = output['transcript']
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
        return updated

    def _register(self, path: Path, name: str, kind: str, elapsed: float, voice: dict[str, Any] | None,
                  provenance: dict[str, Any]) -> dict[str, Any]:
        identifier = new_id()
        destination = self.studio.media_path(identifier)
        x, sr = sf.read(path, dtype='float32', always_2d=True)
        if not np.isfinite(x).all() or not len(x):
            raise ValueError('Conversion produced invalid audio.')
        peak = float(np.max(np.abs(x)))
        if peak > .98:
            x *= .98 / peak
        sf.write(destination, x, sr, subtype='PCM_24')
        sf.write(self.studio.media_path(identifier, '.flac'), x, sr, subtype='PCM_24')
        features = analyze(destination)
        metrics = {'audio_seconds': features['duration'], 'inference_seconds': round(elapsed, 3),
                   'load_seconds': 0, 'rtf': round(elapsed/max(features['duration'], .01), 3),
                   'device': provenance.get('device'), 'gpu_peak_gb': provenance.get('gpu_peak_gb'),
                   'speaker_cosine': None, 'signal_score': features['signal_score']}
        provenance = {**provenance, 'generated_with': 'AURORA Voice Lab', 'provenance_id': identifier,
                      'creation_time': utcnow(), 'voice_profile_id': voice['id'] if voice else None,
                      'audio_sha256': sha256(destination), 'synthetic': True}
        self.studio.media_path(identifier, '.json').write_text(json.dumps({'provenance': provenance, 'metrics': metrics}, indent=2), encoding='utf-8')
        self.studio.store.put('media', {'id': identifier, 'name': name, 'kind': kind, 'analysis': features,
                                       'sha256': provenance['audio_sha256'], 'audio_url': f'/api/media/{identifier}/audio'})
        return self.studio.store.put('results', {'id': identifier, 'text': name, 'voice_name': voice['name'] if voice else kind,
            'voice_id': voice['id'] if voice else None, 'model_id': kind, 'analysis': features, 'metrics': metrics,
            'reference_url': voice['reference_url'] if voice else None, 'audio_url': f'/api/media/{identifier}/audio',
            'provenance': provenance})

    def convert(self, body: dict[str, Any], ctx: JobContext) -> dict[str, Any]:
        source = self.studio.store.get('media', body['media_id'])
        voice = self.studio.get_voice_for_use(body['voice_id'])
        directory = self.studio.settings.data_dir / 'jobs' / ctx.id
        directory.mkdir(parents=True, exist_ok=True)
        source_path = self.studio.media_path(source['id'])
        if source.get('source_audio_available'):
            source_path = self.studio.media_path(source['id'], '.source.wav')
        reference_path = self.studio.media_path(voice['reference_id'])
        started = time.perf_counter()
        artifacts = []
        provenance = {'source_sha256': source['sha256'], 'reference_hash': voice['provenance_hash'], 'controls': body,
                      'engine': 'Seed-VC', 'engine_commit': '51383efd921027683c89e5348211d93ff12ac2a8'}
        checkpoint, config = None, None
        if body.get('training_id'):
            training = self.studio.store.get('training', body['training_id'])
            if training['voice_id'] != voice['id']:
                raise ValueError('The checkpoint belongs to a different voice.')
            expected_mode = body.get("_model_mode") or ('voice' if body['mode'] == 'voice' else 'singing')
            if training['mode'] != expected_mode:
                raise ValueError('The checkpoint mode must match the conversion mode.')
            folder = self.studio.settings.data_dir / 'training' / training['id']
            if training['status'] not in {'completed', 'stopped', 'interrupted'} or not (folder / 'voice-model.pth').is_file():
                raise ValueError('A saved inference checkpoint is required.')
            checkpoint, config = str(folder / 'voice-model.pth'), str(folder / 'config.yaml')
        if body['mode'] == 'cover':
            ctx.progress(5, 'separating_vocals')
            stems = self.run('separate', {'source': str(source_path), 'output': str(directory)}, ctx, vc=True)
            source_path = Path(stems['vocals'])
        ctx.progress(35, 'converting_voice')
        converted = self.run('convert', {'source': str(source_path), 'reference': str(reference_path),
            'output': str(directory / 'converted'), 'singing': body.get("_model_mode", body["mode"]) != "voice", 'steps': body['steps'],
            'key': body['key'], 'auto_key': body['auto_key'], 'cfg': body['similarity'],
            'checkpoint': checkpoint, 'config': config}, ctx, vc=True)
        self.studio.get_voice_for_use(voice['id'])
        elapsed = time.perf_counter() - started
        provenance.update(device=converted.get('device'), gpu_peak_gb=converted.get('gpu_peak_gb'))
        artifacts.append(self._register(Path(converted['path']), 'Converted vocal', 'seed-vc-svc' if body['mode'] != 'voice' else 'seed-vc', elapsed, voice, provenance))
        if body['mode'] == 'cover':
            ctx.progress(80, 'mixing_mastering')
            instrumental = Path(stems['instrumental'])
            vocals, sr = sf.read(converted['path'], dtype='float32')
            backing, backing_sr = sf.read(instrumental, dtype='float32', always_2d=True)
            import librosa
            if backing_sr != sr:
                backing = librosa.resample(backing.T, orig_sr=backing_sr, target_sr=sr).T
            key = converted.get('key', body['key'])
            if key:
                backing = librosa.effects.pitch_shift(backing.T, sr=sr, n_steps=key).T
            length = max(len(vocals), len(backing))
            v = np.pad(master_vocal(vocals, sr), (0, length-len(vocals)))
            b = np.pad(backing, ((0, length-len(backing)), (0, 0)))
            mixed = b * 10**(body['instrumental_db']/20) + v[:, None] * 10**(body['vocal_db']/20)
            mixed_path = directory / 'mixed_cover.wav'
            mastered_path = directory / 'mastered_cover.wav'
            sf.write(mixed_path, mixed, sr, subtype='FLOAT')
            # Global peak normalization preserves dynamics without claiming a full mastering chain.
            mastered = mixed / max(1, float(np.max(np.abs(mixed))) / .97)
            sf.write(mastered_path, mastered, sr, subtype='PCM_24')
            artifacts.append(self._register(instrumental, 'Instrumental', 'demucs', elapsed, None, provenance))
            artifacts.append(self._register(mixed_path, 'Mixed cover', 'song-cover-mix', elapsed, voice, provenance))
            artifacts.append(self._register(mastered_path, 'Mastered cover', 'song-cover-master', elapsed, voice, provenance))
        return {'artifacts': artifacts, 'elapsed_seconds': round(elapsed, 3), 'key': converted.get('key', body['key'])}

    def train(self, body: dict[str, Any], ctx: JobContext) -> dict[str, Any]:
        dataset = self.studio.store.get('datasets', body['dataset_id'])
        voice = self.studio.get_voice_for_use(dataset['voice_id'])
        if not voice.get('model_training_allowed'):
            raise ValueError('Voice training permission has not been granted.')
        if dataset['duration'] < 20 or len(dataset['segments']) < 3:
            raise ValueError('Training requires at least 20 seconds and 3 clean segments. Several minutes are recommended.')
        require_space(self.studio.settings.data_dir, 4*1024**3)
        body = dict(body)
        if body.get('resume_id') and body.get('warm_start_id'):
            raise ValueError('전체 상태 재개와 새 데이터 이어 학습을 동시에 선택할 수 없습니다.')
        identifier = body.get('resume_id') or new_id()
        previous = None
        if body.get('resume_id'):
            previous = self.studio.store.get('training', identifier)
            if previous.get('status') == 'running':
                raise ValueError('이미 실행 중인 학습입니다.')
            if previous['dataset_id'] != dataset['id']:
                raise ValueError('Resume must use the original dataset.')
            if previous['mode'] != body['mode']:
                raise ValueError('Resume must use the original training mode.')
            if body['steps'] <= previous.get('step', 0):
                raise ValueError('The resumed step limit must exceed the saved step.')
            if not (self.studio.settings.data_dir / 'training' / identifier / 'checkpoint.pth').is_file():
                raise ValueError('The resumable checkpoint is missing.')
            # The saved optimizer and RNG state are authoritative when resuming.
            for key in ('seed', 'learning_rate'):
                body[key] = previous.get('training_controls', {}).get(key, body[key])
            body['augment'] = previous.get('training_controls', {}).get('augment', False)
            for key in ('project_id', 'project_revision', 'dataset_hashes', 'warm_start_id'):
                if key in previous:
                    body[key] = previous[key]
        if body.get('warm_start_id') and not body.get('resume_id'):
            parent = self.studio.store.get('training', body['warm_start_id'])
            if parent['voice_id'] != voice['id'] or parent['mode'] != body['mode']:
                raise ValueError('이어 학습은 같은 목소리와 같은 변환 방식의 모델만 사용할 수 있습니다.')
            parent_path = self.studio.settings.data_dir / 'training' / parent['id'] / 'voice-model.pth'
            if parent['status'] not in {'completed', 'stopped', 'interrupted'} or not parent.get('step') or not parent_path.is_file():
                raise ValueError('이어 학습에 필요한 저장된 모델이 없습니다.')
            body['warm_start_checkpoint'] = str(parent_path)
        folder = self.studio.settings.data_dir / 'training' / valid_id(identifier)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'stop').unlink(missing_ok=True)
        record = self.studio.store.put('training', {**(previous or {}), 'id': identifier, 'name': body['name'], 'voice_id': voice['id'],
            'dataset_id': dataset['id'], 'job_id': ctx.id, 'status': 'running', 'mode': body['mode'], 'max_steps': body['steps'],
            'project_id': body.get('project_id'), 'project_revision': body.get('project_revision'),
            'dataset_hashes': body.get('dataset_hashes', []), 'warm_start_id': body.get('warm_start_id'),
            'training_controls': {**{key: body[key] for key in ('seed', 'learning_rate')}, 'augment': body.get('augment', False)}})
        try:
            ctx.progress(5, 'loading_training_models')
            output = self.run('train', {**body, 'run_id': identifier, 'folder': str(folder),
                'dataset': str(self.studio.settings.data_dir / 'datasets' / dataset['id'])}, ctx, vc=True)
            self.studio.get_voice_for_use(voice['id'])
            return self.studio.store.update('training', identifier, **output)
        except BaseException:
            self.studio.store.update('training', identifier, status='interrupted')
            raise
