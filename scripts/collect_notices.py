"""Collect unmodified distribution notices and a machine-readable dependency inventory."""
import json
import os
import shutil
from email.parser import Parser
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'docs/licenses'
DEST.mkdir(parents=True,exist_ok=True)
inventory=[]
for label,base in [('studio',ROOT/'.venv/Lib/site-packages'),('conversion',ROOT/'.venv-vc/Lib/site-packages'),
                   ('bootstrap-build',ROOT.parent/'build-tools')]:
    for directory in base.glob('*.dist-info'):
        metadata=directory/'METADATA'
        if not metadata.is_file():continue
        message=Parser().parsestr(metadata.read_text(encoding='utf-8',errors='replace'),headersonly=True)
        inventory.append({'environment':label,'name':message['Name'],'version':message['Version'],
            'license':message.get('License-Expression') or message.get('License'),
            'project_urls':message.get_all('Project-URL',[]),'homepage':message.get('Home-page')})
        for folder,dirs,files in os.walk(directory):
            for name in files:
                path=Path(folder)/name
                relative=path.relative_to(directory)
                if any(word in name.lower() for word in ('license','copying','notice')) or 'licenses' in relative.parts:
                    target=DEST/label/directory.name/relative
                    target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(path,target)
for package in ('react','react-dom','scheduler','esbuild','typescript'):
    for path in (ROOT/'apps/web/node_modules'/package).glob('*'):
        if path.is_file() and any(word in path.name.lower() for word in ('license','notice')):
            target=DEST/'web'/package/path.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
seed_license=ROOT/'third_party/seed-vc/LICENSE'
shutil.copy2(seed_license,ROOT/'LICENSE')
(DEST/'dependency-inventory.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'distributions':len(inventory),'seed_license_included':True}),flush=True)
