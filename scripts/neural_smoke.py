"""Real neural inference, own synthetic reference, and file-based clone regression."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'packages'))
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
from aurora_studio.app import GenerateRequest
from aurora_studio.config import Settings
from aurora_studio.jobs import JobContext
from aurora_studio.service import Studio


def run(studio, request):
    job = studio.store.put('jobs', {'kind': 'neural_test', 'title': request.model_id, 'status': 'running', 'progress': 0})
    ctx = JobContext(studio.store, job['id'], threading.Event())
    try:
        result = studio.generate(request.model_dump(), ctx)
        studio.store.update('jobs', job['id'], status='completed', progress=100, result=result)
        print(json.dumps({'id': result['id'], 'model': request.model_id, 'metrics': result['metrics']}, ensure_ascii=False), flush=True)
        return result
    except Exception as exc:
        studio.store.update('jobs', job['id'], status='failed', error=type(exc).__name__)
        raise


if __name__ == '__main__':
    studio = Studio(Settings.default())
    started = time.perf_counter()
    text = '안녕하세요. 오늘은 제 컴퓨터에서 새로운 목소리를 만들어 봅니다. 편안하고 즐거운 하루 보내세요.'
    preset = run(studio, GenerateRequest(text=text, model_id='qwen-custom', evaluate=False))
    reference_seconds = preset['metrics']['audio_seconds']
    voice = studio.create_voice({'name': '합성 테스트 음성 · 실제 인물 아님', 'media_id': preset['id'], 'start': 0,
                                 'end': min(reference_seconds, 29.9), 'language': 'ko',
                                 'transcript': text if reference_seconds < 30 else '', 'consent': True,
                                 'single_speaker': True, 'rights_note': 'Project-generated Qwen Sohee synthetic test reference. Not a real person.'})
    clone = run(studio, GenerateRequest(text='오로라 보이스 랩의 음성 복제 시험입니다. 한국어 문장이 새롭게 생성되었습니다.',
                                       model_id='qwen-base', voice_id=voice['id']))
    repeat = run(studio, GenerateRequest(text='같은 목소리를 다시 불러와도 정상적으로 사용할 수 있습니다.',
                                        model_id='qwen-base', voice_id=voice['id'], seed=77))
    report = {'test': 'real_neural_inference', 'reference': 'self-generated synthetic preset, no human identity claim',
              'preset': {'id': preset['id'], 'metrics': preset['metrics']},
              'clone': {'id': clone['id'], 'metrics': clone['metrics']},
              'regression': {'id': repeat['id'], 'metrics': repeat['metrics']},
              'total_seconds': round(time.perf_counter() - started, 2), 'status': 'passed'}
    (studio.settings.data_dir / 'neural-smoke-report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False), flush=True)
    studio.jobs.shutdown()
    studio.models.unload()
