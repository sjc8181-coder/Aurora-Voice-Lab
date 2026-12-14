"""Stage-aware orchestration on top of the existing voice workshop."""
from __future__ import annotations

import json
from fastapi.responses import Response
from starlette.routing import Mount

from .pipeline import CACHE_LIMIT, SeparationCache, StageContext, StageJournal
from .workshop import VoiceWorkshop, install_routes as install_workshop_routes


class PipelineWorkshop(VoiceWorkshop):
    def _execute(self, project_id, operation, body, ctx, function):
        self.authorized(project_id)
        if getattr(ctx, 'pipeline_journal', None):
            ctx.pipeline_journal.begin(operation)
            return function(ctx)
        self._studio.store.update('jobs', ctx.id, project_id=project_id,
                                  pipeline_request={'operation': operation, 'body': body})
        journal = StageJournal(self._studio.store, ctx.id, project_id, operation)
        context = StageContext(ctx, journal)
        journal.begin('preparing')
        try:
            result = function(context)
            journal.begin('publish')
            context.check()
            journal.finish('completed')
            return result
        except Exception as exc:
            status = 'cancelled' if type(exc).__name__ in {'Cancelled', 'CancelledError'} else 'failed'
            journal.finish(status, str(exc))
            raise

    def add(self, project_id, body, ctx):
        return self._execute(project_id, 'data', body, ctx,
                             lambda c: super(PipelineWorkshop, self).add(project_id, body, c))

    def train(self, project_id, body, ctx):
        return self._execute(project_id, 'train', body, ctx,
                             lambda c: super(PipelineWorkshop, self).train(project_id, body, c))

    def continue_training(self, project_id, body, ctx):
        return self._execute(project_id, 'continue', body, ctx,
                             lambda c: super(PipelineWorkshop, self).continue_training(project_id, body, c))

    def test(self, project_id, body, ctx):
        return self._execute(project_id, 'test', body, ctx,
                             lambda c: super(PipelineWorkshop, self).test(project_id, body, c))

    def compare(self, project_id, run_id, ctx):
        return self._execute(project_id, 'compare', {'training_id': run_id}, ctx,
                             lambda c: super(PipelineWorkshop, self).compare(project_id, run_id, c))

    def export(self, project_id, run_id, ctx):
        return self._execute(project_id, 'export', {'training_id': run_id}, ctx,
                             lambda c: super(PipelineWorkshop, self).export(project_id, run_id, c))

    def pipeline_status(self, project_id, training_id=None):
        project = self.summary(project_id)
        identifier = training_id or project.get('active_training_id')
        run = next((r for r in project['runs'] if r['id'] == identifier), None)
        if training_id and not run:
            raise ValueError('The selected model does not belong to this project.')
        stats = project['stats']
        comparison = run.get('comparison') if run else None
        preview_ready = bool(comparison and not (run or {}).get('preview_error'))
        artifacts = [r for r in project['results'] if
                     r.get('provenance', {}).get('training_id') == identifier and
                     r.get('provenance', {}).get('workshop_kind')]
        stages = [
            {'id': 'data', 'name': '데이터 준비', 'ready': stats['ready'],
             'detail': f"{stats['segments']}개 구간 · {stats['duration']/60:.1f}분 · 중복 {stats['duplicates_removed']}개 제외"},
            {'id': 'train', 'name': '모델 학습', 'ready': bool(run and run.get('usable')),
             'detail': f"선택 모델 {(run or {}).get('step', 0):,}스텝 · 미반영 데이터 {stats['pending_seconds']/60:.1f}분"},
            {'id': 'validate', 'name': '학습 전후 비교', 'ready': preview_ready,
             'detail': '비교 음성 준비됨 · 직접 듣고 품질을 판단하세요' if preview_ready else '비교 음성을 생성해 학습 전후를 확인하세요'},
            {'id': 'output', 'name': '결과 생성·저장', 'ready': bool(artifacts),
             'detail': f'{len(artifacts)}개 결과 · WAV/FLAC 저장 가능' if artifacts else '문장·음성·노래 결과를 생성하세요'},
        ]
        jobs = []
        for job in self._studio.store.list('jobs', limit=200):
            pipeline = job.get('pipeline')
            if not pipeline or pipeline.get('project_id') != project_id:
                continue
            pipeline = json.loads(json.dumps(pipeline))
            if job['status'] in {'interrupted', 'cancelled', 'failed'}:
                pipeline['status'] = job['status']
                for step in pipeline['steps']:
                    if step['status'] == 'running':
                        step['status'] = job['status']
            jobs.append({'id': job['id'], 'status': job['status'], 'progress': job.get('progress', 0),
                         'error': job.get('error'), 'pipeline': pipeline,
                         'retryable': job['status'] in {'failed', 'interrupted', 'cancelled'} and
                                      pipeline['operation'] in {'test', 'compare', 'export'}})
            if len(jobs) == 6:
                break
        return {'project_id': project_id, 'training_id': identifier, 'stages': stages, 'jobs': jobs,
                'cache': {'directory': str(SeparationCache(self._ext).root), 'limit_bytes': CACHE_LIMIT,
                          'scope': 'separation-only'},
                'quality_note': '학습 완료나 비교 파일 생성은 음질 향상 판정이 아닙니다.'}

    def pipeline_job(self, project_id, job_id):
        self.authorized(project_id)
        job = self._studio.store.get('jobs', job_id)
        if job.get('pipeline', {}).get('project_id') != project_id:
            raise ValueError('This job does not belong to the selected project.')
        return job

    def retry(self, project_id, job_id):
        job = self.pipeline_job(project_id, job_id)
        if job['status'] not in {'failed', 'interrupted', 'cancelled'}:
            raise ValueError('Only an unsuccessful, stopped job can be retried.')
        request = job['pipeline_request']
        operation, body = request['operation'], request['body']
        if operation not in {'test', 'compare', 'export'}:
            raise ValueError('Use the checkpoint-aware continue-training button for training.')
        if operation == 'test':
            function = lambda c: self.test(project_id, body, c)
        elif operation == 'compare':
            function = lambda c: self.compare(project_id, body['training_id'], c)
        else:
            function = lambda c: self.export(project_id, body['training_id'], c)
        return self._studio.jobs.submit('pipeline', '실패 단계 다시 실행', function)


def install_routes(app, projects):
    install_workshop_routes(app, projects)

    @app.get('/api/projects/{project_id}/pipeline')
    def pipeline_status(project_id: str, training_id: str | None = None):
        return projects.pipeline_status(project_id, training_id)

    @app.post('/api/projects/{project_id}/pipeline/jobs/{job_id}/retry')
    def pipeline_retry(project_id: str, job_id: str):
        return projects.retry(project_id, job_id)

    @app.get('/api/projects/{project_id}/pipeline/jobs/{job_id}/report')
    def pipeline_report(project_id: str, job_id: str):
        job = projects.pipeline_job(project_id, job_id)
        content = json.dumps({'job_id': job['id'], 'status': job['status'],
                              'pipeline': job['pipeline']}, ensure_ascii=False, indent=2)
        return Response(content, media_type='application/json', headers={
            'Content-Disposition': f'attachment; filename="pipeline-{job["id"]}.json"'})

    app.router.routes[:] = [r for r in app.router.routes if not isinstance(r, Mount)] + [
        r for r in app.router.routes if isinstance(r, Mount)]
