"""Persist compute preferences and report the device of the actual worker."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def preference(data_dir: Path) -> dict:
    try:
        saved = json.loads((data_dir / 'compute.json').read_text(encoding='utf-8'))
        return {'mode': saved['mode'] if saved.get('mode') in {'auto', 'cuda'} else 'auto'}
    except (OSError, ValueError, TypeError):
        return {'mode': 'auto'}


def set_preference(data_dir: Path, mode: str) -> dict:
    if mode not in {'auto', 'cuda'}:
        raise ValueError('지원하지 않는 연산 장치 설정입니다.')
    result = {'mode': mode}
    write_json(data_dir / 'compute.json', result)
    return result


def select_device(data_dir: Path, require_cuda: bool = False) -> str:
    import torch
    if torch.cuda.is_available():
        return 'cuda:0'
    if require_cuda or preference(data_dir)['mode'] == 'cuda':
        raise ValueError('CUDA GPU를 사용할 수 없습니다. GPU 진단에서 실행 환경을 확인해 주세요. '
                         'GPU 전용 작업은 CPU로 자동 전환하지 않습니다.')
    return 'cpu'


def record_device(store, job_id: str, device: str, operation: str) -> dict:
    import torch
    runtime = {'device': device, 'operation': operation, 'torch': str(torch.__version__),
               'cuda_version': torch.version.cuda,
               'gpu_name': torch.cuda.get_device_name(0) if device.startswith('cuda') else None,
               'fallback_reason': None if device.startswith('cuda') else 'CUDA를 사용할 수 없어 CPU로 처리합니다.'}
    store.update('jobs', job_id, runtime=runtime)
    return runtime


def compute_status(data_dir: Path, store) -> dict:
    rows = store.list('jobs', 300)
    running = next((r for r in rows if r.get('status') == 'running' and r.get('runtime')), None)
    last = next((r for r in rows if r.get('runtime')), None)
    try:
        health = json.loads((data_dir / 'gpu-health.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        health = None
    return {**preference(data_dir), 'active': running.get('runtime') if running else None,
            'last_execution': last.get('runtime') if last else None, 'diagnostics': health}


def check_runtimes(data_dir: Path, vc_python: Path, ctx) -> dict:
    from .store import utcnow
    rows = []
    code = ("import json,torch; ok=torch.cuda.is_available(); "
            "x=torch.ones((128,128),device='cuda') if ok else None; "
            "y=x@x if ok else None; "
            "print(json.dumps({'torch':str(torch.__version__),'cuda_version':torch.version.cuda,"
            "'gpu_name':torch.cuda.get_device_name(0) if ok else None,"
            "'ready':bool((y==128).all().item()) if ok else False}))")
    for index, (name, python) in enumerate([('tts', Path(sys.executable)), ('training', vc_python)]):
        ctx.progress(10 + index * 45, 'checking_gpu')
        try:
            process = subprocess.Popen([str(python), '-c', code], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding='utf-8', errors='replace', creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            started = time.monotonic()
            try:
                while True:
                    ctx.check()
                    try:
                        output, errors = process.communicate(timeout=.5)
                        break
                    except subprocess.TimeoutExpired:
                        if time.monotonic() - started > 45:
                            raise ValueError('GPU 진단 시간 초과. 시스템 메모리 여유를 확인해 주세요.')
                if process.returncode:
                    raise ValueError('GPU 라이브러리 실행 실패. CUDA 환경 또는 시스템 메모리를 확인해 주세요.')
                rows.append({'runtime': name, **json.loads(output.strip().splitlines()[-1])})
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate(timeout=5)
        except (OSError, ValueError, IndexError) as exc:
            rows.append({'runtime': name, 'ready': False, 'error': str(exc)[:250]})
    result = {'checked_at': utcnow(), 'ready': all(r['ready'] for r in rows), 'runtimes': rows,
              'test': '128x128 matrix multiplication on CUDA in both isolated runtimes'}
    write_json(data_dir / 'gpu-health.json', result)
    return result
