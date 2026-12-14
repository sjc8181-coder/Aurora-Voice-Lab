import importlib.util
import json
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from aurora_studio import resources


@pytest.mark.parametrize('model,expected', [('qwen-base-hq','qwen-base'),('qwen-custom-hq','qwen-custom')])
def test_memory_protection_preserves_model_family(model, expected):
    actual, warning=resources.choose_model(model,memory={'commit_available_gb':6})
    assert actual==expected and '0.6B' in warning


def test_model_is_not_changed_when_memory_sufficient():
    assert resources.choose_model('qwen-base-hq',memory={'commit_available_gb':16})==('qwen-base-hq',None)


def test_explicit_style_is_not_silently_discarded():
    with pytest.raises(ValueError,match='감정 지시'):
        resources.choose_model('qwen-custom-hq',instruction='warm voice',memory={'commit_available_gb':6})


def test_opt_out_never_silently_falls_back():
    with pytest.raises(ValueError,match='1.7B'):
        resources.choose_model('qwen-base-hq',memory_safe=False,memory={'commit_available_gb':6})


def test_critically_low_commit_rejected_before_loading():
    with pytest.raises(ValueError,match='시스템 메모리'):
        resources.choose_model('qwen-base',memory={'commit_available_gb':3})


def test_storage_space_reserves_headroom(tmp_path,monkeypatch):
    Usage=namedtuple('Usage','total used free')
    monkeypatch.setattr(resources.shutil,'disk_usage',lambda p:Usage(1000,980,20))
    with pytest.raises(ValueError,match='저장 공간'):
        resources.require_space(tmp_path,21,reserve_bytes=0)
    resources.require_space(tmp_path,10,reserve_bytes=5)


def test_atomic_wav_survives_transient_windows_file_lock(tmp_path,monkeypatch):
    real=sf.write
    attempts=[]
    def write(*args,**kwargs):
        attempts.append(args[0])
        if len(attempts)==1:raise PermissionError('Temporary scanner lock')
        return real(*args,**kwargs)
    monkeypatch.setattr(sf,'write',write)
    monkeypatch.setattr(resources.time,'sleep',lambda seconds:None)
    path=tmp_path/'segment.wav'
    resources.write_audio_atomic(path,np.zeros(2400),24000,'PCM_16')
    assert len(attempts)==2 and attempts[0]!=attempts[1]
    assert sf.info(path).frames==2400
    assert list(tmp_path.glob('*.wav'))==[path]


def test_live_memory_snapshot_is_finite():
    state=resources.memory_snapshot()
    assert state['commit_available_gb']>=0 and state['physical_available_gb']>=0


def test_launcher_uses_external_storage_without_touching_original(tmp_path):
    spec=importlib.util.spec_from_file_location('storage_launcher_test',Path(__file__).resolve().parents[1]/'scripts/desktop_launcher.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    install=tmp_path/'install';(install/'runtime').mkdir(parents=True)
    (install/'data').mkdir();(install/'data/retained.txt').write_text('original')
    external=tmp_path/'separate_drive'
    (install/'runtime/storage.json').write_text(json.dumps({'data_dir':str(external/'data'),
        'model_dir':str(external/'models'),'cache_dir':str(external/'cache')}),encoding='utf-8')
    app=module.Desktop(install,lambda message:None)
    assert app.environment()['AURORA_DATA_DIR']==str(external/'data')
    assert app.environment()['AURORA_MODEL_DIR']==str(external/'models')
    assert app.environment()['UV_CACHE_DIR']==str(external/'cache')
    assert (install/'data/retained.txt').read_text()=='original'
