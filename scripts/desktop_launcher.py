"""Windows executable entry point with isolated runtime bootstrap and shutdown."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
import zipfile
from pathlib import Path

VERSION = '0.4.0'
NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


class Desktop:
    def __init__(self, directory: Path, progress=print):
        self.directory = directory.resolve()
        self.runtime = self.directory / 'runtime'
        self.app = self.directory / 'app'
        self.data = self.directory / 'data'
        self.models = self.directory / 'models'
        self.cache = self.runtime / 'cache'
        storage_file = self.runtime/'storage.json'
        if storage_file.is_file():
            storage = json.loads(storage_file.read_text(encoding='utf-8-sig'))
            for key, attribute in [('data_dir','data'),('model_dir','models'),('cache_dir','cache')]:
                if key in storage:
                    path = Path(storage[key])
                    if not path.is_absolute(): raise ValueError('Storage paths must be absolute.')
                    setattr(self, attribute, path.resolve())
        self.progress = progress
        self.process = None
        self.url = None
        self.token = None
        self.log = None
        self.installation = hashlib.sha256(str(self.directory).encode()).hexdigest()[:16]
        self.cancel = threading.Event()
        self.instance_lock = None
        for path in (self.runtime, self.data, self.models, self.cache/'tmp'):
            path.mkdir(parents=True, exist_ok=True)
        self.bundle = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent))
        self.uv = self.bundle / 'uv.exe'
        self.python = self.runtime / 'venv' / 'Scripts' / 'python.exe'
        self.vc_python = self.runtime / 'venv-vc' / 'Scripts' / 'python.exe'

    def environment(self):
        env = dict(os.environ)
        # Do not inherit another application's Python environment.
        env.pop('PYTHONHOME', None)
        env.pop('PYTHONPATH', None)
        env['UV_PYTHON_INSTALL_DIR'] = str(self.runtime/'python')
        env['UV_CACHE_DIR'] = str(self.cache)
        env['TEMP'] = env['TMP'] = str(self.cache/'tmp')
        env['CUDA_MODULE_LOADING'] = 'LAZY'
        env['AURORA_DATA_DIR'] = str(self.data)
        env['AURORA_MODEL_DIR'] = str(self.models)
        env['AURORA_VC_PYTHON'] = str(self.vc_python)
        env['AURORA_INSTANCE_ID'] = self.installation
        env['HF_HUB_DISABLE_TELEMETRY'] = '1'
        env['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
        env['PYTHONIOENCODING'] = 'utf-8'
        env['DO_NOT_TRACK'] = '1'
        return env

    def command(self, args):
        self.log.write(('COMMAND '+str(args[0])+' '+str(args[1])+'\n').encode('utf-8'))
        self.log.flush()
        result = subprocess.Popen([str(arg) for arg in args], cwd=self.app, env=self.environment(),
                                stdout=self.log, stderr=self.log, creationflags=NO_WINDOW)
        try:
            while result.poll() is None:
                if self.cancel.wait(.2):
                    raise RuntimeError('설치를 취소했습니다. 다시 실행하면 설치를 이어서 진행합니다.')
        finally:
            if result.poll() is None:
                result.terminate()
                try: result.wait(timeout=5)
                except subprocess.TimeoutExpired: result.kill(); result.wait(timeout=5)
        if result.returncode:
            raise RuntimeError('설치 또는 실행에 실패했습니다. data/launcher.log를 확인해 주세요.')

    def prepare(self):
        import msvcrt
        self.instance_lock = (self.runtime/'launcher.lock').open('a+b')
        try:
            self.instance_lock.seek(0)
            if not self.instance_lock.read(1):
                self.instance_lock.write(b'0'); self.instance_lock.flush()
            self.instance_lock.seek(0)
            msvcrt.locking(self.instance_lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            self.instance_lock.close(); self.instance_lock = None
            raise RuntimeError('이 설치 폴더의 프로그램이 이미 실행 중입니다. 기존 제어 창을 사용해 주세요.') from None
        self.log = (self.data/'launcher.log').open('ab', buffering=0)
        payload = self.bundle/'payload.zip'
        if payload.is_file():
            digest = hashlib.sha256(payload.read_bytes()).hexdigest()
            marker = self.app/'.payload-sha256'
            if not marker.exists() or marker.read_text().strip() != digest:
                self.progress('프로그램 파일을 준비하고 있습니다.')
                self.app.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(payload) as archive:
                    for entry in archive.infolist():
                        if self.cancel.is_set(): raise RuntimeError('설치를 취소했습니다.')
                        target = (self.app/entry.filename).resolve()
                        if not target.is_relative_to(self.app.resolve()):
                            raise RuntimeError('Invalid application bundle path.')
                        if not entry.is_dir():
                            target.parent.mkdir(parents=True, exist_ok=True)
                            with archive.open(entry) as source, target.open('wb') as destination:
                                shutil.copyfileobj(source,destination)
                marker.write_text(digest)
        if not (self.app/'scripts/start_studio.py').is_file():
            raise RuntimeError('프로그램 파일을 찾을 수 없습니다. 배포 실행파일을 다시 실행해 주세요.')
        ready=self.runtime/'ready.json'
        lock_hash=hashlib.sha256((self.app/'requirements-studio.lock').read_bytes()+(self.app/'requirements-conversion.lock').read_bytes()).hexdigest()
        installed=False
        if ready.is_file() and self.python.is_file() and self.vc_python.is_file():
            try: installed=json.loads(ready.read_text())['lock_hash']==lock_hash
            except (ValueError,KeyError): pass
        if not installed:
            if shutil.disk_usage(self.directory).free < 20*1024**3:
                raise RuntimeError('처음 설치에는 여유 공간 20 GB 이상이 필요합니다. 여유 있는 드라이브로 폴더를 옮겨 주세요.')
            self.progress('Python 실행 환경 설치 중. 첫 실행에는 인터넷 연결이 필요합니다.')
            for name,lock in [('venv','requirements-studio.lock'),('venv-vc','requirements-conversion.lock')]:
                python=self.runtime/name/'Scripts/python.exe'
                if not python.is_file():
                    self.command([self.uv,'venv','--python','3.12','--managed-python',self.runtime/name])
                self.progress('GPU 라이브러리 설치 중. 약 3.4 GB를 다운로드합니다.')
                self.command([self.uv,'pip','install','--python',python,'torch==2.8.0','torchaudio==2.8.0',
                              '--index-url','https://download.pytorch.org/whl/cu128'])
                self.progress('음성 처리 라이브러리를 설치하고 있습니다.')
                self.command([self.uv,'pip','install','--python',python,'--no-deps','-r',self.app/lock])
            self.command([self.python,'-c','import fastapi, torch, soundfile, qwen_tts; assert torch.__version__.startswith("2.8.")'])
            self.command([self.vc_python,'-c','import torch, demucs, resemblyzer, transformers'])
            ready.write_text(json.dumps({'version':VERSION,'lock_hash':lock_hash}),encoding='utf-8')
        self.progress('기본 음성 모델을 준비하고 있습니다. 최초 약 4 GB 다운로드.')
        self.command([self.python,self.app/'scripts/install_models.py','qwen-custom','qwen-base'])

    @staticmethod
    def fetch(url, data=None, token=None):
        headers={'Content-Type':'application/json'}
        if token: headers['X-Aurora-Token']=token
        request=urllib.request.Request(url,data=data,headers=headers)
        with urllib.request.urlopen(request,timeout=3) as response:
            return json.load(response)

    def start(self):
        if self.cancel.is_set(): raise RuntimeError('실행을 취소했습니다.')
        self.progress('로컬 스튜디오를 시작하고 있습니다.')
        installation=self.installation
        port_file=self.runtime/'server.json'
        if port_file.is_file():
            try:
                previous=json.loads(port_file.read_text())
                url=previous['url']
                if previous['installation']==installation and self.fetch(url+'/health').get('instance_id')==installation:
                    self.url=url
                    self.token=self.fetch(url+'/api/session')['token']
                    return url
            except (OSError,ValueError,KeyError): pass
        for port in range(7860,7900):
            with socket.socket() as sock:
                try: sock.bind(('127.0.0.1',port))
                except OSError: continue
                break
        else:
            raise RuntimeError('7860~7899 포트가 모두 사용 중입니다.')
        self.url=f'http://127.0.0.1:{port}'
        self.process=subprocess.Popen([str(self.python),str(self.app/'scripts/start_studio.py'),'--port',str(port)],
            cwd=self.app,env=self.environment(),stdout=self.log,stderr=self.log,creationflags=NO_WINDOW)
        deadline=time.monotonic()+90
        while time.monotonic()<deadline:
            if self.cancel.is_set(): raise RuntimeError('실행을 취소했습니다.')
            if self.process.poll() is not None:
                raise RuntimeError('스튜디오 서버가 종료되었습니다. data/launcher.log를 확인해 주세요.')
            try:
                health=self.fetch(self.url+'/health')
                if health.get('service')=='aurora-voice-lab-studio' and health.get('instance_id')==installation:
                    self.token=self.fetch(self.url+'/api/session')['token']
                    port_file.write_text(json.dumps({'url':self.url,'pid':self.process.pid,'installation':installation}))
                    return self.url
            except (OSError,ValueError): pass
            time.sleep(.3)
        raise RuntimeError('스튜디오가 제한 시간 안에 시작되지 않았습니다.')

    def stop(self):
        self.cancel.set()
        if self.url and self.token:
            try: self.fetch(self.url+'/api/shutdown',b'{}',self.token)
            except (OSError,ValueError): pass
        if self.process:
            try: self.process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                if os.name == 'nt':
                    # The Windows venv executable redirects to a child Python.
                    # Terminating only the redirector leaves the server running.
                    subprocess.run(['taskkill', '/PID', str(self.process.pid), '/T', '/F'],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                else:
                    self.process.terminate()
                self.process.wait(timeout=5)
        if self.log:
            self.log.close();self.log=None
        if self.instance_lock:
            self.instance_lock.close();self.instance_lock=None


def gui(directory):
    import tkinter as tk
    from tkinter import ttk
    window=tk.Tk()
    window.title('AURORA Voice Lab')
    window.geometry('550x355')
    window.minsize(500,330)
    window.configure(bg='#192b25')
    events=queue.Queue()
    desktop=Desktop(directory,lambda message:events.put(('message',message)))
    tk.Label(window,text='AURORA',font=('Georgia',31),fg='#c6e8ba',bg='#192b25').pack(pady=(27,4))
    tk.Label(window,text='VOICE LAB / LOCAL STUDIO',font=('Bahnschrift',9),fg='#9db39a',bg='#192b25').pack()
    status=tk.StringVar(value='실행 준비 중…')
    tk.Label(window,textvariable=status,font=('Malgun Gothic',10),fg='#f0f4e8',bg='#192b25',wraplength=470,justify='center').pack(pady=27)
    bar=ttk.Progressbar(window,mode='indeterminate',length=390);bar.pack();bar.start(12)
    buttons=tk.Frame(window,bg='#192b25');buttons.pack(pady=24)
    open_button=tk.Button(buttons,text='스튜디오 열기',state='disabled',command=lambda:webbrowser.open(desktop.url),
                          font=('Malgun Gothic',10),bg='#c6e8ba',fg='#192b25',relief='flat',padx=20,pady=8)
    open_button.pack(side='left',padx=5)
    tk.Button(buttons,text='작업 폴더',command=lambda:os.startfile(str(desktop.data)),font=('Malgun Gothic',10),
              bg='#344a3c',fg='#dce8d5',relief='flat',padx=20,pady=8).pack(side='left',padx=5)
    ready=False
    closing=False
    def close():
        nonlocal closing
        if closing:return
        closing=True;status.set('진행 중인 작업을 정리하고 종료합니다.');bar.start(12)
        desktop.cancel.set()
        def stop():
            boot_thread.join(timeout=15)
            desktop.stop();events.put(('closed',None))
        threading.Thread(target=stop,daemon=True).start()
    tk.Button(buttons,text='앱 종료',command=close,font=('Malgun Gothic',10),bg='#344a3c',fg='#dce8d5',relief='flat',padx=20,pady=8).pack(side='left',padx=5)
    tk.Label(window,text='오디오는 이 컴퓨터에서 처리됩니다.',font=('Malgun Gothic',8),fg='#849b7b',bg='#192b25').pack()
    window.protocol('WM_DELETE_WINDOW',close)
    def boot():
        try:desktop.prepare();url=desktop.start();events.put(('ready',url))
        except Exception as exc:events.put(('error',str(exc)))
    def drain():
        nonlocal ready
        try:
            while True:
                kind,value=events.get_nowait()
                if kind=='closed':window.destroy();return
                if kind=='message':status.set(value)
                elif kind=='ready':
                    if not closing:
                        ready=True;bar.stop();open_button.configure(state='normal');status.set('스튜디오 실행 중 · '+value);webbrowser.open(value)
                elif kind=='error':
                    ready=True;bar.stop();status.set(value)
        except queue.Empty:pass
        window.after(150,drain)
    boot_thread=threading.Thread(target=boot,daemon=True)
    boot_thread.start();drain();window.mainloop()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--generate-test',action='store_true')
    parser.add_argument('--directory')
    parser.add_argument('--report')
    args=parser.parse_args()
    directory=Path(args.directory) if args.directory else Path(sys.executable).resolve().parent
    if not getattr(sys,'frozen',False) and not args.directory:
        directory=Path(__file__).resolve().parents[1]/'desktop'
    if args.self_test:
        desktop=Desktop(directory,lambda text:None)
        try:
            desktop.prepare();url=desktop.start();health=desktop.fetch(url+'/health')
            models=desktop.fetch(url+'/api/models')
            assert health['instance_id'] == desktop.installation
            assert all(any(m['id']==name and m['installed'] for m in models) for name in ('qwen-base','qwen-custom'))
            report={'status':'passed','health':health,'models':[{'id':m['id'],'installed':m['installed']} for m in models],
                    'executable':str(Path(sys.executable).name),'url':url}
            if args.generate_test:
                report['neural_results'] = []
                voices = desktop.fetch(url+'/api/voices')
                demo = next((voice for voice in voices if voice['name'].startswith('합성 테스트') and voice['consent_status']), None)
                requests = [{'text':'실행파일에서 새로운 음성을 생성합니다.', 'model_id':'qwen-custom','language':'ko','seed':42}]
                if demo:
                    requests.append({'text':'같은 목소리로 실행파일을 다시 확인합니다.', 'model_id':'qwen-base',
                                     'voice_id':demo['id'],'language':'ko','seed':42})
                for request in requests:
                    job = desktop.fetch(url+'/api/generate',json.dumps(request).encode('utf-8'),desktop.token)
                    deadline = time.monotonic()+600
                    while job['status'] in {'queued','running'} and time.monotonic()<deadline:
                        time.sleep(.5)
                        job = desktop.fetch(url+'/api/jobs/'+job['id'])
                    if job['status'] != 'completed':
                        raise RuntimeError('Packaged neural generation failed: '+str(job.get('error',job['status'])))
                    result = job['result']
                    assert result['metrics']['audio_seconds'] > .5
                    with urllib.request.urlopen(url+result['audio_url'],timeout=5) as response:
                        assert response.read(4) == b'RIFF'
                    report['neural_results'].append({'id':result['id'],'model_id':result['model_id'],'metrics':result['metrics'],
                                                     'wav_download_verified':True})
        except Exception as exc:
            if args.report: Path(args.report).write_text(json.dumps({'status':'failed','error':str(exc)},ensure_ascii=False,indent=2),encoding='utf-8')
            raise SystemExit(1)
        finally:desktop.stop()
        try:
            desktop.fetch(url+'/health')
            raise RuntimeError('Shutdown verification failed: the local server is still running.')
        except (OSError,ValueError):
            report['shutdown_verified'] = True
        if args.report:Path(args.report).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    else:
        gui(directory)
