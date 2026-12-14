"""File-based VC, SVC, separation and analysis checks on project-generated audio."""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'packages'))
from aurora_studio.config import Settings
from aurora_studio.extensions import Extensions
from aurora_studio.jobs import JobContext
from aurora_studio.service import Studio


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('operation',choices=['voice','singing','cover','analyze','diarize'])
    args=parser.parse_args()
    studio=Studio(Settings.default(),enable_queue=False)
    ext=Extensions(studio)
    voice=next(v for v in studio.store.list('voices') if v['name'].startswith('합성 테스트'))
    source=studio.store.get('media',voice['media_id'])
    job=studio.store.put('jobs',{'kind':'extension_test','title':args.operation,'status':'running','progress':0})
    ctx=JobContext(studio.store,job['id'],threading.Event())
    started=time.perf_counter()
    try:
        if args.operation in {'voice','singing','cover'}:
            result=ext.convert({'media_id':source['id'],'voice_id':voice['id'],'mode':args.operation,
                'steps':12 if args.operation=='voice' else 20,'key':0,'auto_key':False,'similarity':.7,
                'vocal_db':0,'instrumental_db':-3,'training_id':None},ctx)
        elif args.operation=='analyze':
            result=ext.analyze_media(source['id'],'ko',1,ctx)
        else:
            result=ext.run('diarize',{'source':str(studio.media_path(source['id'])),'speakers':2},ctx,vc=True)
        studio.store.update('jobs',job['id'],status='completed',progress=100,result=result)
        report={'operation':args.operation,'status':'passed','elapsed_seconds':round(time.perf_counter()-started,2),'result':result}
        (studio.settings.data_dir/f'{args.operation}-smoke-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({'operation':args.operation,'status':'passed','elapsed_seconds':report['elapsed_seconds']},ensure_ascii=False),flush=True)
    except Exception as exc:
        studio.store.update('jobs',job['id'],status='failed',error=str(exc))
        print('Failed job:',job['id'],flush=True)
        raise
