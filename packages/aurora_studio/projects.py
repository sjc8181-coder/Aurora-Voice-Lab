"""Cumulative voice projects, immutable data revisions, and reviewable model exports."""
from __future__ import annotations

import json
import os
import shutil
import zipfile
from pathlib import Path

from .audio import sha256
from .device import write_json
from .resources import require_space
from .store import new_id, utcnow, valid_id


class Projects:
    def __init__(self, studio, extensions):
        self.studio, self.ext = studio, extensions
        self.store, self.data = studio.store, studio.settings.data_dir

    def authorized(self, identifier):
        project = self.store.get('projects', identifier)
        voice = self.studio.get_voice_for_use(project['voice_id'])
        if not voice.get('model_training_allowed'):
            raise ValueError('이 목소리의 모델 학습 허용이 필요합니다.')
        return project, voice

    def create(self, body):
        voice = self.studio.get_voice_for_use(body['voice_id'])
        if not voice.get('model_training_allowed'):
            raise ValueError('목소리 등록에서 모델 학습을 허용한 프로필을 선택해 주세요.')
        existing = next((p for p in self.store.list('projects', 100000) if p['voice_id'] == voice['id']), None)
        if existing:
            return self.summary(existing['id'])
        datasets = [d['id'] for d in reversed(self.store.list('datasets', 100000))
                    if d['voice_id'] == voice['id'] and d.get('mode') != 'project_snapshot']
        row = self.store.put('projects', {'name': body['name'], 'voice_id': voice['id'],
            'dataset_ids': datasets, 'revision': 1 if datasets else 0, 'events': [], 'updated_at': utcnow()})
        return self.summary(row['id'])

    def _segments(self, project):
        unique, duplicates, rejected, sources = {}, 0, 0, []
        for identifier in project['dataset_ids']:
            dataset = self.store.get('datasets', identifier)
            if dataset['voice_id'] != project['voice_id']:
                raise ValueError('다른 목소리의 데이터셋을 프로젝트에 넣을 수 없습니다.')
            rejected += len(dataset.get('rejected', []))
            sources.append({'dataset_id': identifier, 'name': dataset['name'],
                'source_sha256': dataset.get('source_sha256'), 'speaker': dataset.get('selected_speaker'),
                'media_id': dataset.get('source_media_id'), 'duration': dataset['duration'],
                'accepted': len(dataset['segments']), 'rejected': len(dataset.get('rejected', []))})
            for segment in dataset['segments']:
                digest = segment['sha256']
                if digest in unique:
                    duplicates += 1
                else:
                    unique[digest] = {**segment, 'dataset_id': identifier,
                                      'source_media_id': dataset.get('source_media_id')}
        return list(unique.values()), duplicates, rejected, sources

    def summary(self, identifier):
        project = self.store.get('projects', identifier)
        rows, duplicates, rejected, sources = self._segments(project)
        runs = [r for r in self.store.list('training', 100000) if r.get('project_id') == identifier]
        results = [r for r in self.store.list('results', 100000)
                   if r.get('provenance', {}).get('project_id') == identifier]
        completed = [r for r in runs if r.get('checkpoint_sha256') and r.get('step', 0) > 0]
        trained_ids = {h for r in completed for h in r.get('dataset_hashes', [])}
        duration = sum(r['end'] - r['start'] for r in rows)
        pending = sum(r['end'] - r['start'] for r in rows if r['sha256'] not in trained_ids)
        ready = duration >= 20 and len(rows) >= 3
        train_status = 'running' if any(r['status'] == 'running' for r in runs) else (
            'new_data' if completed and pending > .001 else 'trained' if completed else 'ready' if ready else 'needs_data')
        return {**project, 'sources': sources, 'runs': runs, 'results': results,
                'stats': {'recordings': len({(s.get('source_sha256') or s.get('media_id') or s['dataset_id'], s.get('speaker')) for s in sources}),
                          'segments': len(rows), 'duration': round(duration, 3),
                          'pending_seconds': round(pending, 3), 'duplicates_removed': duplicates,
                          'rejected_segments': rejected, 'mean_signal_score': round(sum(r['signal_score'] for r in rows)/max(1, len(rows)), 1),
                          'ready': ready, 'status': train_status},
                'quality_status': 'comparison_available' if any(r.get('comparison') for r in runs) else 'not_evaluated'}

    def add(self, identifier, body, ctx):
        project, voice = self.authorized(identifier)
        if not body['single_speaker_confirmed']:
            raise ValueError('추가할 모든 녹음이 같은 허용된 화자인지 확인해 주세요.')
        added, skipped, failures = [], [], []
        for index, source in enumerate(body['sources']):
            ctx.progress(5 + int(index / len(body['sources']) * 80), 'preparing_project_data')
            media = self.store.get('media', source['media_id'])
            existing = [self.store.get('datasets', d) for d in project['dataset_ids']]
            if any(d.get('source_sha256') == media['sha256'] and
                   d.get('selected_speaker') == source.get('speaker') for d in existing):
                skipped.append(media['name'])
                continue
            try:
                dataset = self.ext.create_dataset({'name': media['name'][:80], 'media_id': media['id'],
                    'voice_id': voice['id'], 'language': voice['language'], 'speaker': source.get('speaker'),
                    'mode': 'quick', 'quality_threshold': body['quality_threshold'],
                    'single_speaker_confirmed': True}, ctx)
            except (ValueError, OSError) as exc:
                failures.append({'name': media['name'], 'error': str(exc)[:250]})
                continue
            self.authorized(identifier)
            added.append(dataset['id'])
            project = self.store.update('projects', identifier,
                dataset_ids=[*project['dataset_ids'], dataset['id']], revision=project['revision']+1,
                updated_at=utcnow())
        report = {'at': utcnow(), 'added_recordings': len(added), 'skipped_duplicates': skipped,
                  'failures': failures, 'revision': project['revision']}
        self.store.update('projects', identifier, events=[report, *project.get('events', [])][:50])
        if failures and not added and not skipped:
            raise ValueError('추가된 녹음이 없습니다. ' + failures[0]['error'])
        return {'project': self.summary(identifier), 'report': report}

    def snapshot(self, identifier, ctx):
        project, voice = self.authorized(identifier)
        rows, duplicates, rejected, sources = self._segments(project)
        duration = sum(r['end'] - r['start'] for r in rows)
        if len(rows) < 3 or duration < 20:
            raise ValueError('중복 제거 후 3구간, 20초 이상이 필요합니다. 깨끗하고 다양한 녹음을 추가해 주세요.')
        latest = next((d for d in self.store.list('datasets', 100000)
                       if d.get('project_id') == identifier and d.get('revision') == project['revision']), None)
        if latest:
            return latest
        previous = next((d for d in self.store.list('datasets', 100000) if d.get('project_id') == identifier), None)
        previous_split = {r['sha256']: r['split'] for r in previous['segments']} if previous else {}
        # Existing train/validation membership never changes as new recordings arrive.
        validation = {h for h, split in previous_split.items() if split == 'validation'}
        for row in rows:
            if row['sha256'] not in previous_split and int(row['sha256'][:8], 16) % 10 == 0:
                validation.add(row['sha256'])
        if not previous_split:
            ordered = sorted(rows, key=lambda r: r['sha256'])
            validation = {r['sha256'] for r in ordered[:max(1, len(rows)//10)]}
        if not validation or len(validation) >= len(rows):
            raise ValueError('학습과 비교용 구간을 분리할 수 없습니다. 새 녹음을 추가해 주세요.')
        require_space(self.data, int(duration * 24000 * 3))
        dataset_id = new_id()
        folder = self.data / 'datasets' / dataset_id
        folder.mkdir(parents=True)
        segments = []
        for index, row in enumerate(rows):
            ctx.progress(10 + int(index/len(rows)*75), 'freezing_project_data')
            source = (self.data / 'datasets' / valid_id(row['dataset_id']) / row['audio']).resolve()
            if not source.is_relative_to((self.data/'datasets'/row['dataset_id']).resolve()):
                raise ValueError('Invalid segment path.')
            if sha256(source) != row['sha256']:
                raise ValueError('녹음 구간이 변경되었습니다. 해당 녹음을 다시 추가해 주세요.')
            destination = folder / (row['sha256'] + '.wav')
            # Immutable snapshots must not share writable hard links with source datasets.
            shutil.copy2(source, destination)
            segments.append({**row, 'audio': destination.name,
                             'split': 'validation' if row['sha256'] in validation else 'train'})
        result = {'id': dataset_id, 'name': project['name'] + ' / 데이터 v' + str(project['revision']),
            'voice_id': voice['id'], 'project_id': identifier, 'revision': project['revision'],
            'created_at': utcnow(), 'mode': 'project_snapshot', 'duration': round(duration, 3),
            'segments': segments, 'rejected': [], 'duplicates_removed': duplicates,
            'source_dataset_ids': project['dataset_ids'], 'quality_rejected': rejected,
            'speaker_confirmed_by_user': True}
        write_json(folder / 'manifest.json', result)
        self.authorized(identifier)
        return self.store.put('datasets', result)

    def train(self, identifier, body, ctx):
        project, voice = self.authorized(identifier)
        dataset = self.snapshot(identifier, ctx)
        request = {**body, 'dataset_id': dataset['id'], 'project_id': identifier,
                   'project_revision': dataset['revision'], 'dataset_hashes': [r['sha256'] for r in dataset['segments']],
                   'name': (project['name'] + ' / 학습 ' + utcnow()[:16])[:80], 'resume_id': None}
        if body.get('warm_start_id'):
            previous = self.store.get('training', body['warm_start_id'])
            if previous.get('project_id') != identifier:
                raise ValueError('같은 프로젝트의 학습 모델을 선택해 주세요.')
        return self.ext.train(request, ctx)

    def compare(self, identifier, run_id, ctx):
        project, voice = self.authorized(identifier)
        run = self.store.get('training', run_id)
        if run.get('project_id') != identifier or run.get('status') not in {'completed', 'stopped', 'interrupted'} or not run.get('step'):
            raise ValueError('이 프로젝트의 저장된 학습 모델을 선택해 주세요.')
        dataset = self.store.get('datasets', run['dataset_id'])
        heldout = [r for r in dataset['segments'] if r.get('split') == 'validation']
        if not heldout:
            raise ValueError('학습에서 제외된 비교용 녹음이 없습니다.')
        source = self.data / 'datasets' / dataset['id'] / heldout[0]['audio']
        output_dir = self.data / 'jobs' / ctx.id
        output_dir.mkdir(parents=True, exist_ok=True)
        artifacts = []
        for label, trained in [('학습 전', False), ('학습 후', True)]:
            ctx.progress(10 if not trained else 55, 'comparing_checkpoint')
            folder = self.data / 'training' / run['id']
            response = self.ext.run('convert', {'source': str(source),
                'reference': str(self.studio.media_path(voice['reference_id'])),
                'output': str(output_dir / ('trained' if trained else 'baseline')),
                'singing': run['mode'] == 'singing', 'steps': 12, 'key': 0, 'auto_key': False, 'cfg': .7,
                'seed': 42, 'checkpoint': str(folder/'voice-model.pth') if trained else None,
                'config': str(folder/'config.yaml'),
                'baseline_config': str(folder/'config.yaml') if not trained else None}, ctx, vc=True)
            self.authorized(identifier)
            artifacts.append(self.ext._register(Path(response['path']), project['name'] + ' / ' + label,
                'seed-vc-comparison', response.get('elapsed_seconds', 0), voice,
                {'project_id': identifier, 'training_id': run['id'], 'comparison_role': 'trained' if trained else 'baseline',
                 'heldout_sha256': heldout[0]['sha256'], 'device': response.get('device'),
                 'gpu_peak_gb': response.get('gpu_peak_gb'), 'engine': 'Seed-VC', 'seed': 42}))
        comparison = {'created_at': utcnow(), 'baseline_id': artifacts[0]['id'], 'trained_id': artifacts[1]['id'],
            'heldout_sha256': heldout[0]['sha256'], 'quality_improved': None,
            'note': '같은 비교용 구간과 난수 시드로 생성했습니다. 음질 개선 여부는 청취 비교가 필요합니다.'}
        self.store.update('training', run_id, comparison=comparison)
        return {'comparison': comparison, 'artifacts': artifacts}

    def export(self, identifier, run_id, ctx):
        project, voice = self.authorized(identifier)
        run = self.store.get('training', run_id)
        if run.get('project_id') != identifier or run.get('status') not in {'completed', 'stopped', 'interrupted'} or not run.get('step'):
            raise ValueError('저장된 모델만 내보낼 수 있습니다.')
        folder = self.data / 'training' / run['id']
        files = [folder/'voice-model.pth', folder/'config.yaml', folder/'dataset_manifest.json', folder/'environment.json']
        if any(not p.is_file() for p in files):
            raise ValueError('모델 또는 학습 기록이 없습니다. 학습 기록을 확인해 주세요.')
        require_space(self.data, sum(p.stat().st_size for p in files))
        export_id = new_id()
        destination = self.data / 'exports' / (export_id+'.zip')
        destination.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(destination.with_suffix('.tmp'), 'w', zipfile.ZIP_STORED) as archive:
            for index, path in enumerate(files):
                ctx.progress(10+index*18, 'exporting_model')
                archive.write(path, path.name)
            archive.writestr('model-info.json', json.dumps({'project_name': project['name'], 'project_id': identifier,
                'training_id': run_id, 'mode': run['mode'], 'step': run['step'], 'data_revision': run.get('project_revision'),
                'model_sha256': sha256(files[0]), 'engine': 'Seed-VC', 'created_at': utcnow(),
                'parent_training_id': run.get('warm_start_id'), 'quality_improved': None}, ensure_ascii=False, indent=2))
            archive.writestr('README.txt', 'AURORA Seed-VC conversion model. Not a Qwen TTS model.\n'
                'Use voice-model.pth with config.yaml in the matching voice/singing mode.\n'
                'Original recordings and optimizer state are not included.\n'
                'The resumable checkpoint stays in the local project.\n'
                'Training completion does not establish improved perceptual quality.\n')
            license_path = self.ext.root / 'third_party/seed-vc/LICENSE'
            if license_path.is_file():
                archive.write(license_path, 'SEED-VC-LICENSE')
        self.authorized(identifier)
        destination.with_suffix('.tmp').replace(destination)
        self.store.update('training', run_id, export_id=export_id)
        return {'export_id': export_id, 'download_url': f'/api/projects/{identifier}/exports/{export_id}',
                'bytes': destination.stat().st_size}

    def export_path(self, identifier, export_id):
        self.authorized(identifier)
        export_id = valid_id(export_id)
        if not any(r.get('project_id') == identifier and r.get('export_id') == export_id for r in self.store.list('training', 100000)):
            raise KeyError('Export not found.')
        return self.data / 'exports' / (export_id + '.zip')
