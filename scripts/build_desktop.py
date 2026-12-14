"""Build a standalone bootstrap EXE, source archive and a prepared local release."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
WORKSPACE=ROOT.parents[1]
BUILD=ROOT/'build-desktop'
OUT=WORKSPACE/'outputs'
RELEASE=OUT/'AURORA-Voice-Lab'


def include_files():
    groups=['packages/aurora_studio','apps/web/dist','apps/web/src','configs','third_party/seed-vc','docs']
    excluded={'__pycache__','.git','checkpoints','runs','examples','node_modules','.cache'}
    for group in groups:
        base=ROOT/group
        if not base.exists():continue
        for folder,directories,files in os.walk(base):
            directories[:]=[d for d in directories if d not in excluded]
            for filename in files:
                path=Path(folder)/filename
                if path.suffix not in {'.pyc','.pyo'}:
                    yield path,path.relative_to(ROOT).as_posix()
    scripts=['start_studio.py','install_models.py','extension_worker.py','seed_training.py','desktop_launcher.py','download_seed.py']
    for name in scripts:yield ROOT/'scripts'/name,'scripts/'+name
    for name in ['requirements-studio.lock','requirements-conversion.lock','MODELS.md','TRAINING.md','VOICE_CLONING.md',
                 'SONG_COVER.md','BENCHMARK.md','TROUBLESHOOTING.md','LICENSES.md','LICENSE','PRIVACY.md','INSTALL_WINDOWS.md','INSTALL_LINUX.md']:
        path=ROOT/name
        if path.is_file():yield path,name
    for name in ['package.json','pnpm-lock.yaml','pnpm-workspace.yaml','tsconfig.json','build.mjs']:
        yield ROOT/'apps/web'/name,'apps/web/'+name
    yield ROOT/'docs/RELEASE_README.md','README.md'
    yield ROOT/'docs/STUDIO_ARCHITECTURE.md','ARCHITECTURE.md'


def link_tree(source:Path,destination:Path):
    for folder,directories,files in os.walk(source):
        directories[:]=[name for name in directories if name not in {'.cache','__pycache__'}]
        target=destination/Path(folder).relative_to(source)
        target.mkdir(parents=True,exist_ok=True)
        for name in files:
            src,dst=Path(folder)/name,target/name
            if dst.exists():continue
            try:os.link(src,dst)
            except OSError:shutil.copy2(src,dst)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--uv',required=True)
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    args.uv = str(Path(args.uv).resolve(strict=True))
    BUILD.mkdir(parents=True,exist_ok=True);RELEASE.mkdir(parents=True,exist_ok=True)
    payload=BUILD/'payload.zip'
    files=list(include_files())
    with zipfile.ZipFile(payload,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path,relative in files:archive.write(path,relative)
    icon=BUILD/'aurora.ico'
    # Programmatic application glyph, not a generated photograph or edited user image.
    from PIL import Image,ImageDraw,ImageFont
    image=Image.new('RGBA',(256,256),(25,43,37,255))
    draw=ImageDraw.Draw(image)
    font_path=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts/georgiai.ttf'
    font=ImageFont.truetype(str(font_path),230)
    draw.text((57,-16),'a',font=font,fill=(198,232,186,255))
    image.save(icon,sizes=[(16,16),(32,32),(48,48),(64,64),(128,128),(256,256)])
    command=[sys.executable,'-m','PyInstaller','--noconfirm','--clean','--onefile','--windowed',
             '--name','AuroraVoiceLab','--icon',str(icon),'--distpath',str(RELEASE),
             '--workpath',str(BUILD/'pyinstaller'),'--specpath',str(BUILD),
             '--add-data',str(payload)+os.pathsep+'.','--add-binary',str(Path(args.uv))+os.pathsep+'.',
             str(ROOT/'scripts/desktop_launcher.py')]
    subprocess.run(command,check=True)
    with zipfile.ZipFile(payload) as archive:archive.extractall(RELEASE/'app')
    (RELEASE/'app/.payload-sha256').write_text(hashlib.sha256(payload.read_bytes()).hexdigest())
    # This artifact includes the complete GPL-covered source, not just bytecode.
    with zipfile.ZipFile(OUT/'AURORA-Voice-Lab-source.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path,relative in files:archive.write(path,relative)
        for folder in ['tests']:
            for path in (ROOT/folder).glob('*.py'):archive.write(path,path.relative_to(ROOT).as_posix())
        for path in (ROOT/'scripts').glob('*.py'):
            if path.name not in {'start_studio.py','install_models.py','extension_worker.py','seed_training.py','desktop_launcher.py','download_seed.py'}:
                archive.write(path,'scripts/'+path.name)
        for path in (ROOT/'scripts').glob('*.ps1'):archive.write(path,'scripts/'+path.name)
    with zipfile.ZipFile(OUT/'AURORA-Voice-Lab-Windows.zip','w',zipfile.ZIP_DEFLATED) as archive:
        archive.write(RELEASE/'AuroraVoiceLab.exe','AuroraVoiceLab.exe')
        guide=ROOT/'docs/PROJECT_GUIDE.md';archive.write(guide,'START_HERE.md')
    shutil.copy2(ROOT/'docs/PROJECT_GUIDE.md', OUT/'PROJECT_GUIDE.md')
    shutil.copy2(ROOT/'docs/PROJECT_GUIDE.md', OUT/'START_HERE.md')
    if args.prepare:
        env=dict(os.environ)
        env['UV_PYTHON_INSTALL_DIR']=str(RELEASE/'runtime/python')
        env['UV_CACHE_DIR']=str(WORKSPACE/'work/uv-cache')
        env.pop('PYTHONPATH',None)
        uv=str(args.uv)
        for name,lock in [('venv','requirements-studio.lock'),('venv-vc','requirements-conversion.lock')]:
            directory=RELEASE/'runtime'/name
            python=directory/'Scripts/python.exe'
            if not python.is_file():subprocess.run([uv,'venv','--python','3.12','--managed-python',str(directory)],env=env,check=True)
            subprocess.run([uv,'pip','install','--python',str(python),'torch==2.8.0','torchaudio==2.8.0',
                            '--index-url','https://download.pytorch.org/whl/cu128'],env=env,check=True)
            subprocess.run([uv,'pip','install','--python',str(python),'--no-deps','-r',str(ROOT/lock)],env=env,check=True)
        link_tree(ROOT/'models',RELEASE/'models')
        # Only self-generated demo audio/profiles are included; acceptance-training checkpoints remain in the working folder.
        (RELEASE/'data').mkdir(exist_ok=True)
        import sqlite3
        source_db=sqlite3.connect(ROOT/'data/studio.sqlite3')
        dest_db=sqlite3.connect(RELEASE/'data/studio.sqlite3')
        source_db.backup(dest_db);source_db.close();dest_db.close()
        link_tree(ROOT/'data/media',RELEASE/'data/media')
        lock_hash=hashlib.sha256((ROOT/'requirements-studio.lock').read_bytes()+(ROOT/'requirements-conversion.lock').read_bytes()).hexdigest()
        (RELEASE/'runtime/ready.json').write_text(json.dumps({'version':'0.3.0','lock_hash':lock_hash}),encoding='utf-8')
    executable=RELEASE/'AuroraVoiceLab.exe'
    sha=hashlib.sha256(executable.read_bytes()).hexdigest()
    (OUT/'SHA256SUMS.txt').write_text(f'{sha}  AURORA-Voice-Lab/AuroraVoiceLab.exe\n',encoding='ascii')
    print(json.dumps({'executable':str(executable),'bytes':executable.stat().st_size,'sha256':sha}),flush=True)


if __name__=='__main__':main()
