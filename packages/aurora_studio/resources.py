"""Resource preflight without importing a neural runtime."""
from __future__ import annotations
import ctypes
import os
import shutil
import time
import uuid
from pathlib import Path

GIB = 1024 ** 3


def memory_snapshot() -> dict[str, float]:
    import psutil
    physical = psutil.virtual_memory()
    available_commit = physical.available + psutil.swap_memory().free
    if os.name == 'nt':
        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in ('total_phys', 'avail_phys', 'total_page', 'avail_page',
                                                       'total_virtual', 'avail_virtual', 'avail_extended')]
        state = MemoryStatus()
        state.length = ctypes.sizeof(state)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            raise OSError('Unable to read Windows memory availability.')
        available_commit = state.avail_page
    return {'physical_available_gb': round(physical.available/GIB, 2),
            'commit_available_gb': round(available_commit/GIB, 2)}


def resource_snapshot(data: Path, models: Path) -> dict:
    memory = memory_snapshot()
    return {**memory, 'data_free_gb': round(shutil.disk_usage(data).free/GIB, 2),
            'model_free_gb': round(shutil.disk_usage(models).free/GIB, 2),
            'data_directory': str(data), 'model_directory': str(models)}


def require_space(path: Path, additional_bytes: int = 0, reserve_bytes: int = 128*1024**2) -> None:
    while not path.exists():
        path = path.parent
    free = shutil.disk_usage(path).free
    required = int(additional_bytes) + reserve_bytes
    if free < required:
        raise ValueError(f'저장 공간이 부족합니다. {path.drive or path} 여유 {free/GIB:.2f} GB, '
                         f'이번 작업에 최소 {required/GIB:.2f} GB가 필요합니다. 저장 위치를 변경해 주세요.')


def choose_model(model_id: str, memory_safe: bool = True, instruction: str = '',
                 memory: dict | None = None) -> tuple[str, str | None]:
    available = (memory if memory is not None else memory_snapshot())['commit_available_gb']
    # Conservative admission estimates, not measured per-model memory guarantees.
    if available < 4.5:
        raise ValueError(f'시스템 메모리 여유가 {available:.1f} GB로 부족합니다. '
                         '다른 메모리 사용 프로그램을 닫은 뒤 다시 시도해 주세요. GPU 여유와는 별개입니다.')
    if model_id.endswith('-hq') and available < 10:
        if not memory_safe or instruction.strip():
            raise ValueError(f'1.7B 모델은 현재 시스템 메모리 여유({available:.1f} GB)에서 실패할 위험이 큽니다. '
                             '0.6B 모델을 선택해 주세요. 감정 지시는 자동으로 삭제하지 않습니다.')
        replacement = model_id.removesuffix('-hq')
        return replacement, (f'메모리 보호: 시스템 여유 {available:.1f} GB로, 요청한 1.7B 대신 같은 종류의 '
                             '0.6B 모델을 사용했습니다. 원래 선택과 실제 모델은 생성 기록에 저장됩니다.')
    return model_id, None


def write_audio_atomic(path: Path, audio, sample_rate: int, subtype: str) -> None:
    """Avoid reusing a just-deleted WAV path while Windows scanners hold it open."""
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    error = None
    for attempt in range(3):
        temporary = path.with_name(f'.{path.stem}.{uuid.uuid4().hex}.tmp{path.suffix}')
        try:
            sf.write(str(temporary), audio, sample_rate, subtype=subtype)
            info = sf.info(str(temporary))
            if info.frames != len(audio):
                raise OSError('Audio write was incomplete.')
            temporary.replace(path)
            return
        except (OSError, sf.LibsndfileError) as exc:
            error = exc
            require_space(path.parent, len(audio)*8)
            if attempt < 2:
                time.sleep(.15*(attempt+1))
        finally:
            try: temporary.unlink(missing_ok=True)
            except OSError: pass
    raise ValueError(f'오디오 파일 저장에 실패했습니다 ({type(error).__name__}). '
                     '저장 공간과 폴더 쓰기 권한을 확인해 주세요. 기존 원본은 변경하지 않았습니다.') from error
