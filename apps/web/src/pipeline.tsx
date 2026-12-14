import React, {useEffect, useState} from 'react';
import './pipeline.css';

type Request = <T>(path: string, init?: RequestInit) => Promise<T>;
type Step = {phase: string; label: string; status: string; elapsed_seconds?: number; saved_seconds?: number; error?: string};
type PipelineJob = {id: string; status: string; progress: number; retryable: boolean; error?: string; pipeline: {operation: string; cache_hits: number; avoided_compute_seconds: number; elapsed_seconds: number; steps: Step[]}};
type Snapshot = {stages: {id: string; name: string; ready: boolean; detail: string}[]; jobs: PipelineJob[]; cache: {directory: string; limit_bytes: number}; quality_note: string};
const status: Record<string,string> = {completed:'완료', running:'진행 중', queued:'대기', failed:'실패', interrupted:'중단됨', cancelled:'취소됨', cached:'이전 결과 재사용'};
const names: Record<string,string> = {test:'목소리 결과 생성', compare:'학습 전후 비교', export:'모델 내보내기', train:'새 모델 학습', continue:'이어 학습', data:'학습 데이터 준비'};
const seconds = (value = 0) => value >= 60 ? `${(value/60).toFixed(1)}분` : `${value.toFixed(1)}초`;

export function PipelinePanel({request, projectId, trainingId, onNotice, onError}: {request: Request; projectId: string; trainingId?: string; onNotice: (text: string) => void; onError: (text: string) => void}) {
  const [data, setData] = useState<Snapshot>();
  const [error, setError] = useState('');
  const [retrying, setRetrying] = useState('');
  useEffect(() => {
    let live = true;
    let timer: ReturnType<typeof setTimeout>;
    setData(undefined); setError('');
    const load = async () => {
      try {
        const value = await request<Snapshot>(`/projects/${projectId}/pipeline${trainingId ? `?training_id=${encodeURIComponent(trainingId)}` : ''}`);
        if(live) {setData(value); setError('');}
      } catch(e) {if(live) setError(String(e));}
      finally {if(live) timer = setTimeout(load, 3000);}
    };
    void load();
    return () => {live = false; clearTimeout(timer);};
  }, [projectId, trainingId]);
  async function retry(job: PipelineJob) {
    setRetrying(job.id);
    try {
      await request(`/projects/${projectId}/pipeline/jobs/${job.id}/retry`, {method:'POST', body:'{}'});
      onNotice('다시 실행을 예약했습니다. 검증된 분리 결과가 있으면 재사용합니다.');
    } catch(e) {onError(String(e));}
    finally {setRetrying('');}
  }
  const active = data?.jobs.some(j => ['queued','running'].includes(j.status));
  return <section className="panel pipeline-panel" aria-label="단계별 작업 관리">
    <div className="workshop-heading"><div><span className="eyebrow">STAGE CONTROL</span><h3>내 목소리의 발전 단계</h3></div><span className="pill">GPU 순차 처리 · 중복 분리 생략</span></div>
    {error && <p role="alert">단계 정보를 불러오지 못했습니다. 자동으로 다시 연결합니다. {error}</p>}
    {!data && !error && <p>프로젝트의 단계와 저장된 작업 기록을 불러옵니다.</p>}
    {data && <>
      <ol className="pipeline-roadmap">{data.stages.map((stage,index) => <li key={stage.id} data-ready={stage.ready}><span className="pipeline-number">0{index+1}</span><strong>{stage.name}</strong><span className="pipeline-state">{stage.ready ? '준비됨' : '다음 작업 필요'}</span><p>{stage.detail}</p></li>)}</ol>
      <p className="muted">{data.quality_note} 새 음성은 이어 학습 후 반영되며, 노래의 음정 보존에는 가창용 모델이 필요합니다.</p>
      <details><summary>재사용 방식 · 저장 공간</summary><p>같은 원곡과 같은 분리 설정은 SHA-256으로 확인한 보컬·반주를 재사용합니다. 모델을 바꿔도 재분리는 생략할 수 있지만 목소리 변환은 선택한 모델로 새로 실행합니다.</p><p>캐시 최대 {(data.cache.limit_bytes/1024**3).toFixed(0)}GB. 한도에 도달하면 기존 파일을 삭제하지 않고 새 캐시 저장만 생략합니다.</p><code className="workshop-path">{data.cache.directory}</code></details>
      <div className="pipeline-history"><h4>최근 단계 기록 · 재접속해도 유지됩니다</h4>{!data.jobs.length && <p className="muted">다음 데이터 추가·학습·변환 작업부터 단계별 기록이 표시됩니다.</p>}
        {data.jobs.map((job,index) => <details key={job.id} open={index === 0} className="pipeline-job"><summary>{names[job.pipeline.operation] || job.pipeline.operation} · {status[job.status] || job.status} · {seconds(job.pipeline.elapsed_seconds)}</summary>
          {['running','queued'].includes(job.status) && <progress max={100} value={job.progress} aria-label="전체 작업 진행률"/>}
          {job.pipeline.cache_hits > 0 && <p className="pipeline-saved">분리 결과 {job.pipeline.cache_hits}회 재사용 · 이전 실행 기준 약 {seconds(job.pipeline.avoided_compute_seconds)} 분리 연산 생략</p>}
          <ol className="pipeline-timeline">{job.pipeline.steps.map((step,i) => <li key={`${i}-${step.phase}`} data-status={step.status}><strong>{step.label}</strong><span>{status[step.status] || step.status}</span><time>{step.elapsed_seconds === undefined ? '처리 중' : seconds(step.elapsed_seconds)}</time>{step.error && <p role="alert">{step.error}</p>}</li>)}</ol>
          {job.error && <p role="alert">{job.error}</p>}
          <div className="button-row"><a href={`/api/projects/${projectId}/pipeline/jobs/${job.id}/report`} download>단계별 시간 보고서</a>{job.retryable && <button disabled={!!retrying || active} onClick={() => void retry(job)}>실패 작업 다시 시도</button>}</div>
          {job.retryable && <p className="muted">원래 입력으로 다시 실행합니다. 유효한 분리 캐시만 재사용하며, 학습은 체크포인트 이어 학습 버튼으로 재개하세요.</p>}
        </details>)}
      </div>
    </>}
  </section>;
}
