from __future__ import annotations
import json
import sys
import threading
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'packages'))
from aurora_studio.config import Settings
from aurora_studio.extensions import Extensions
from aurora_studio.jobs import JobContext
from aurora_studio.service import Studio


if __name__=='__main__':
    studio=Studio(Settings.default(),enable_queue=False)
    ext=Extensions(studio)
    neural=json.loads((studio.settings.data_dir/'neural-smoke-report.json').read_text(encoding='utf-8'))
    rows=[]
    for kind in ['preset','clone','regression']:
        job=studio.store.put('jobs',{'kind':'evaluation','title':kind+' ASR test','status':'running','progress':0})
        ctx=JobContext(studio.store,job['id'],threading.Event())
        result=ext.evaluate_result(neural[kind]['id'],ctx)
        studio.store.update('jobs',job['id'],status='completed',progress=100)
        row={'case':kind,'expected':result['normalized_text'],'recognized':result['recognized_text'],
             'asr_cer':result['metrics']['asr_cer'],'asr_wer':result['metrics']['asr_wer']}
        rows.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
    report={'results':rows,'method':'Whisper-small independent ASR; not human transcription or MOS.',
            'threshold':.2,'status':'passed' if all(r['asr_cer']<=.2 for r in rows) else 'quality_issue'}
    (studio.settings.data_dir/'asr-acceptance-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    if report['status']!='passed':raise SystemExit(1)
