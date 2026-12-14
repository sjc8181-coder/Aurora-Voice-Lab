import React, {useEffect, useState} from 'react';
import {PipelinePanel} from './pipeline';

type Request = <T>(path: string, init?: RequestInit) => Promise<T>;
type Media = {id: string; name: string; audio_url?: string; duration?: number; kind?: string};
type Voice = {id: string; name: string; model_training_allowed?: boolean};
type Artifact = {id: string; name?: string; text?: string; model_id?: string; audio_url?: string; flac_url?: string; provenance?: {training_id?: string; workshop_kind?: string; comparison_role?: string}};
type Run = {id: string; name: string; mode: string; status: string; step: number; steps: number; usable: boolean; can_resume: boolean; folder: string; preview_error?: string; warm_start_id?: string; files: {kind: string; name: string; bytes: number; url: string}[]; comparison?: {baseline_id: string; trained_id: string}};
type Project = {id: string; name: string; voice_id: string; active_training_id?: string; runs: Run[]; results: Artifact[]; storage: {data: string; models: string}; stats: {duration: number; segments: number; pending_seconds: number; ready: boolean; duplicates_removed: number; rejected_segments: number}; sources: {name: string; duration: number}[]};
type Job = {id: string; kind: string; status: string; progress: number; phase?: string; error?: string; result?: unknown};
const post = (body?: unknown): RequestInit => ({method: 'POST', body: JSON.stringify(body || {})});
const phaseNames: Record<string, string> = {queued: '대기 중', preparing: '준비 중', training: 'GPU 학습 중', converting: '목소리 변환 중', separating: '보컬과 반주 분리 중', mixing: '반주와 믹싱 중', mastering: '최종 음량 처리 중', generating_test_sentence: '테스트 문장 생성 중', completed: '완료'};
const statusNames: Record<string, string> = {completed: '저장 완료', stopped: '중지 후 저장', interrupted: '저장 지점 복구 가능', running: '학습 중', queued: '대기 중', failed: '실패', cancelled: '취소됨'};
const minutes = (n = 0) => `${(n / 60).toFixed(1)}분`;

function AudioResult({item}: {item: Artifact}) {
  const url = item.audio_url || `/api/media/${item.id}/audio`;
  const labels: Record<string,string> = {'song-cover-master':'완성된 노래 · 마스터', 'song-cover-mix':'원곡 반주와 합친 노래', 'demucs':'분리한 원곡 반주', 'seed-vc':'변환된 목소리', 'seed-vc-svc':'변환된 가창 보컬'};
  const role = item.provenance?.comparison_role;
  const title = role === 'baseline' ? '학습 전 기본 모델' : role === 'trained' ? '학습 후 선택 모델' : item.name || labels[item.model_id || ''] || item.text || '학습 목소리 결과';
  return <article className="workshop-audio"><strong>{title}</strong><audio controls preload="none" src={url}/><div className="button-row"><a href={`${url.split('?')[0]}?download=true`} download>WAV 저장</a><a href={item.flac_url || `${url.split('?')[0]}?format=flac&download=true`} download>FLAC 저장</a></div></article>;
}

export function VoiceWorkshop({request, media, voices, onNotice, onError}: {request: Request; media: Media[]; voices: Voice[]; onNotice: (s: string) => void; onError: (s: string) => void}) {
  const [projects, setProjects] = useState<Project[]>([]);
  const [projectId, setProjectId] = useState(localStorage.getItem('aurora-project') || '');
  const [selected, setSelected] = useState('');
  const [kind, setKind] = useState<'text'|'speech'|'song'>('text');
  const [text, setText] = useState('안녕하세요. 학습한 목소리를 지금 들어 보고 있습니다. 오늘도 좋은 하루 보내세요.');
  const [sourceId, setSourceId] = useState('');
  const [files, setFiles] = useState<File[]>([]);
  const [confirmed, setConfirmed] = useState(false);
  const [threshold, setThreshold] = useState(55);
  const [extraSteps, setExtraSteps] = useState(500);
  const [augment, setAugment] = useState(false);
  const [newMode, setNewMode] = useState('voice');
  const [diffusion, setDiffusion] = useState(25);
  const [key, setKey] = useState(0);
  const [voiceId, setVoiceId] = useState('');
  const [name, setName] = useState('');
  const [jobs, setJobs] = useState<Job[]>([]);
  const [activeJob, setActiveJob] = useState('');
  const [busy, setBusy] = useState(false);
  const [dataNotice, setDataNotice] = useState('');
  const project = projects.find(p => p.id === projectId) || projects[0];
  const run = project?.runs.find(r => r.id === selected) || project?.runs.find(r => r.id === project.active_training_id) || project?.runs.find(r => r.usable);
  const active = jobs.find(j => j.id === activeJob);
  const working = busy || !!active && ['queued', 'running'].includes(active.status);
  const learned = project?.runs.filter(r => r.usable) || [];
  const source = media.find(m => m.id === sourceId);
  const results = (project?.results || []).filter(r => r.provenance?.training_id === run?.id && r.provenance?.workshop_kind).slice(0, 12);

  async function refresh() {
    const p = await request<Project[]>('/projects');
    setProjects(p);
    setJobs(await request<Job[]>('/jobs'));
  }
  useEffect(() => {let mounted = true; const load = async () => {try {if(mounted) await refresh();} catch(e) {if(mounted) onError(String(e));}}; void load(); const timer = setInterval(load, 3000); return () => {mounted = false; clearInterval(timer);};}, []);
  useEffect(() => {setSelected(''); setActiveJob('');}, [projectId]);
  async function action(fn: () => Promise<void>) {setBusy(true); try {await fn(); await refresh();} catch(e) {onError(String(e));} finally {setBusy(false);}}
  async function enqueue(path: string, body?: unknown) {
    const job = await request<Job>(path, post(body)); setActiveJob(job.id); setJobs(prev => [job, ...prev]);
    onNotice('작업을 시작했습니다. 완료되면 이 화면에 결과가 나타납니다.');
  }
  async function waitJob(job: Job): Promise<any> {
    for (;;) {const current = await request<Job>(`/jobs/${job.id}`); setJobs(prev => [current, ...prev.filter(j => j.id !== current.id)]);
      if(current.status === 'completed') return current.result;
      if(['failed','cancelled','interrupted'].includes(current.status)) throw new Error(current.error || '파일 처리에 실패했습니다.');
      await new Promise(resolve => setTimeout(resolve, 1500));}
  }
  async function upload(file: File) {
    const form = new FormData(); form.append('file', file);
    const job = await request<Job>('/media', {method: 'POST', body: form});
    setActiveJob(job.id); const result = await waitJob(job); return result.id as string;
  }
  async function addData() {
    if(!project) return;
    const ids: string[] = [];
    for(const file of files) ids.push(await upload(file));
    const job = await request<Job>(`/projects/${project.id}/sources`, post({sources: ids.map(media_id => ({media_id, speaker: null})), quality_threshold: threshold, single_speaker_confirmed: confirmed}));
    setActiveJob(job.id); await waitJob(job); setFiles([]);
    setDataNotice('데이터 정리 완료. 아래 총 학습량이 갱신되었습니다. 새 데이터는 이어 학습을 실행해야 모델에 반영됩니다.');
  }
  async function selectRun(id: string) {if(!project) return; setSelected(id); await request(`/projects/${project.id}/training/${id}/select`, post());}

  return <div className="voice-workshop">
    <section className="workshop-hero"><div><span className="eyebrow">MY VOICE WORKSHOP</span><h2>넣고, 학습하고,<br/>바로 들어보세요.</h2><p>같은 프로젝트에 음성을 계속 추가하세요. 학습 파일과 결과를 한곳에서 관리합니다.</p></div><div className="workshop-steps"><span>01 음성 추가</span><span>02 이어 학습</span><span>03 듣기 · 노래 변환</span></div></section>
    <section className="panel"><div className="workshop-heading"><h3>내 목소리 프로젝트</h3><span className="pill">내 PC에서 처리</span></div>
      {projects.length > 0 && <label>프로젝트<select value={project?.id || ''} onChange={e => {setProjectId(e.target.value); localStorage.setItem('aurora-project', e.target.value);}}>{projects.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</select></label>}
      <details open={!projects.length}><summary>새 목소리 프로젝트 만들기</summary><div className="workshop-grid"><label>등록한 목소리<select value={voiceId} onChange={e => setVoiceId(e.target.value)}><option value="">목소리 선택</option>{voices.filter(v => v.model_training_allowed).map(v => <option key={v.id} value={v.id}>{v.name}</option>)}</select></label><label>프로젝트 이름<input value={name} onChange={e => setName(e.target.value)} placeholder="나의 목소리"/></label></div><button disabled={busy || !voiceId || !name.trim()} onClick={() => void action(async () => {const p = await request<Project>('/projects', post({voice_id: voiceId, name})); setProjectId(p.id); localStorage.setItem('aurora-project', p.id);})}>프로젝트 만들기</button><p className="muted">목소리가 없으면 먼저 음성 라이브러리에서 권리·동의를 확인하여 등록하세요.</p></details>
      {project && <p className="workshop-path">데이터 저장 위치 <code>{project.storage.data}</code><br/>기본 모델 <code>{project.storage.models}</code></p>}
    </section>
    {project && <>
      <PipelinePanel request={request} projectId={project.id} trainingId={run?.id} onNotice={onNotice} onError={onError}/>
      <section className="panel workshop-model"><div className="workshop-heading"><h3>사용할 학습 모델</h3><strong>{learned.length}개 저장됨</strong></div>
        {learned.length ? <><label>모델 선택<select value={run?.id || ''} onChange={e => void action(() => selectRun(e.target.value))}>{learned.map(r => <option key={r.id} value={r.id}>{r.name} · {r.step.toLocaleString()}스텝 · {r.mode === 'singing' ? '가창' : '말소리'}</option>)}</select></label>
          {run && <><div className="workshop-model-facts"><strong>{run.step.toLocaleString()} <small>학습 스텝</small></strong><span>{statusNames[run.status] || run.status}</span><span>{run.mode === 'singing' ? '가창 전용 / 음정 조건 사용' : '말소리 학습 모델'}</span></div><div className="button-row"><button onClick={() => void action(async () => {await request(`/projects/${project.id}/training/${run.id}/open-folder`, post());})}>학습 파일 폴더 열기</button>{run.files.filter(f => ['model','config'].includes(f.kind)).map(f => <a key={f.kind} className="workshop-file" href={f.url} download>{f.name} · {(f.bytes / 1048576).toFixed(1)}MB</a>)}</div><details><summary>재학습 체크포인트 · 설정 · 내보내기</summary><p className="muted">voice-model.pth는 변환용, checkpoint.pth는 같은 학습을 재개하는 파일입니다. 앱에서는 직접 파일을 불러올 필요 없이 위 모델만 선택하면 됩니다.</p><div className="button-row">{run.files.filter(f => !['model','config'].includes(f.kind)).map(f => <a key={f.kind} href={f.url} download>{f.name}</a>)}<button disabled={working} onClick={() => void action(() => enqueue(`/projects/${project.id}/training/${run.id}/export`))}>모델 ZIP 만들기</button></div><code className="workshop-path">{run.folder}</code></details></>}
        </> : <p>아직 저장된 학습 모델이 없습니다. 아래에서 음성을 추가하고 첫 학습을 시작하세요.</p>}
      </section>
      <section className="panel"><div className="workshop-heading"><h3>선택한 모델로 바로 만들기</h3><span>학습된 가중치 실제 사용</span></div>
        <div className="workshop-tabs" role="tablist" aria-label="학습 목소리 사용 방법">{([['text','문장으로 듣기'],['speech','음성 바꾸기'],['song','노래 커버']] as const).map(([id,label]) => <button role="tab" aria-selected={kind === id} className={kind === id ? 'active' : ''} key={id} onClick={() => setKind(id)}>{label}</button>)}</div>
        {kind === 'text' ? <><label>듣고 싶은 문장<textarea rows={3} maxLength={1000} value={text} onChange={e => setText(e.target.value)}/></label><p className="muted">문장을 기본 TTS로 읽은 뒤 선택한 학습 모델로 음색을 바꿉니다. TTS 자체를 재학습하는 방식은 아닙니다.</p></> : <><label>{kind === 'song' ? '원곡 음원 올리기' : '바꿀 음성 올리기'}<input type="file" accept="audio/*,video/*" disabled={working} onChange={e => {const file = e.target.files?.[0]; if(file) void action(async () => {setSourceId(await upload(file));});}}/></label><label>또는 이미 올린 파일<select value={sourceId} onChange={e => setSourceId(e.target.value)}><option value="">파일 선택</option>{media.map(m => <option key={m.id} value={m.id}>{m.name}</option>)}</select></label>{source && <audio controls preload="none" src={source.audio_url || `/api/media/${source.id}/audio`}/>}</>}
        {kind === 'song' && <p className="workshop-callout">보컬 분리 → 선택 모델로 목소리 변환 → 원곡 반주와 합치기 → WAV/FLAC 결과. 본인에게 사용 권한이 있는 음원만 사용하세요.{run?.mode === 'voice' && <strong> 현재 모델은 말소리용입니다. 음색 변환은 가능하지만 원곡 음정 보존이 제한됩니다. 가창 품질을 우선하면 가창용 모델을 따로 학습하세요.</strong>}</p>}
        <details><summary>변환 품질 설정</summary><div className="workshop-grid"><label>변환 정밀도<select value={diffusion} onChange={e => setDiffusion(Number(e.target.value))}><option value={12}>빠른 확인 · 12</option><option value={25}>균형 · 25</option><option value={40}>정밀 · 40</option></select></label><label>키 변경 · 가창 모델 전용<input type="number" min={-12} max={12} value={run?.mode === 'voice' ? 0 : key} disabled={run?.mode === 'voice'} onChange={e => setKey(Number(e.target.value))}/></label></div></details>
        <button className="primary workshop-primary" disabled={working || !run?.usable || (kind !== 'text' && !sourceId) || (kind === 'text' && !text.trim())} onClick={() => void action(() => enqueue(`/projects/${project.id}/test`, {training_id: run!.id, kind, text, media_id: sourceId || null, steps: diffusion, key: run?.mode === 'voice' ? 0 : key, similarity: 0.7, vocal_db: 0, instrumental_db: 0}))}>{kind === 'song' ? '이 학습 목소리로 노래 만들기' : kind === 'speech' ? '이 학습 목소리로 바꾸기' : '이 학습 목소리로 문장 듣기'}</button>
        {active && <div className="workshop-progress" role="status"><strong>{statusNames[active.status] || phaseNames[active.status] || active.status}</strong><span>{phaseNames[active.phase || ''] || active.phase}</span><progress max={100} value={active.status === 'completed' ? 100 : active.progress}/>{active.error && <p role="alert">{active.error}</p>}{active.status === 'completed' && (active.result as {download_url?: string})?.download_url && <a href={(active.result as {download_url: string}).download_url} download>완성된 모델 ZIP 내려받기</a>}</div>}
        {results.length > 0 && <div className="workshop-results"><h4>선택한 모델의 생성 결과</h4>{results.map(item => <AudioResult key={item.id} item={item}/>)}</div>}
        {run?.comparison && <details open><summary>학습 전 / 학습 후 들어보기</summary><div className="workshop-grid"><AudioResult item={project.results.find(r => r.id === run.comparison?.baseline_id) || {id: run.comparison.baseline_id, name:'학습 전 기본 모델'}}/><AudioResult item={project.results.find(r => r.id === run.comparison?.trained_id) || {id: run.comparison.trained_id, name:'학습 후 선택 모델'}}/></div><p className="muted">학습에 넣지 않은 같은 음성으로 비교합니다. 학습 완료가 음질 향상을 보장하지는 않습니다.</p></details>}
        {run && <button disabled={working} onClick={() => void action(() => enqueue(`/projects/${project.id}/training/${run.id}/compare`))}>학습 전후 비교 음성 만들기</button>}{run?.preview_error && <p className="muted">모델은 저장되어 있습니다. 자동 미리듣기 오류: {run.preview_error}</p>}
      </section>
      <section className="panel"><div className="workshop-heading"><h3>음성 추가하고 계속 학습하기</h3><span>기존 목소리를 이어서 발전</span></div><div className="workshop-model-facts"><strong>{minutes(project.stats.duration)}<small>누적 학습 데이터</small></strong><span>{project.stats.segments}개 구간</span><span>아직 학습하지 않은 데이터 {minutes(project.stats.pending_seconds)}</span></div>
        <label>같은 사람의 새 음성 추가 · 여러 파일 가능<input type="file" multiple accept="audio/*,video/*" disabled={working} onChange={e => setFiles(Array.from(e.target.files || []))}/></label>{files.length > 0 && <p>{files.length}개 파일 선택됨</p>}
        <label className="workshop-check"><input type="checkbox" checked={confirmed} onChange={e => setConfirmed(e.target.checked)}/>선택한 파일은 학습 권한이 있으며 대상 화자 한 명의 음성입니다. 여러 화자는 먼저 데이터 분석에서 분리합니다.</label>
        <details><summary>데이터 품질 기준</summary><label>최소 품질 점수<input type="number" min={0} max={100} value={threshold} onChange={e => setThreshold(Number(e.target.value))}/></label><p>낮은 품질 구간과 중복 음성을 제외합니다. 음성 추가만으로 학습 모델이 변경되지는 않습니다.</p></details>
        <button disabled={working || !files.length || !confirmed} onClick={() => void action(addData)}>선택한 음성 추가 · 데이터 정리</button>{dataNotice && <p className="workshop-callout" role="status">{dataNotice}</p>}
        <div className="workshop-grid"><label>추가로 학습할 스텝<input type="number" min={1} max={20000} step={100} value={extraSteps} onChange={e => setExtraSteps(Number(e.target.value))}/></label><label className="workshop-check"><input type="checkbox" checked={augment} onChange={e => setAugment(e.target.checked)}/>새 학습 버전에 약한 음량·노이즈 증강 사용</label></div>
        <p className="muted">새 음성이 없으면 저장된 지점에서 재개합니다. 새 음성이 있으면 선택 모델의 가중치를 이어받은 새 버전을 만듭니다. 같은 학습을 재개할 때는 기존 증강 설정을 유지합니다.</p>
        {run && <button className="primary workshop-primary" disabled={working || !project.stats.ready} onClick={() => void action(() => enqueue(`/projects/${project.id}/continue`, {training_id: run.id, additional_steps: extraSteps, augment}))}>선택 모델에서 {extraSteps.toLocaleString()}스텝 더 학습</button>}
        <details open={!run}><summary>{run ? '고급: 별도 모델 새로 학습하기' : '첫 학습 시작하기'}</summary><label>학습 종류<select value={newMode} onChange={e => setNewMode(e.target.value)}><option value="voice">말소리 학습</option><option value="singing">가창 전용 학습 · 노래 보컬 데이터 권장</option></select></label><button disabled={working || !project.stats.ready} onClick={() => void action(() => enqueue(`/projects/${project.id}/train`, {mode: newMode, steps: extraSteps, learning_rate: 0.00001, save_every: 25, seed: 42, warm_start_id: null, augment}))}>새 모델 학습 시작</button></details>
        {!project.stats.ready && <p className="workshop-callout">학습하려면 정리된 음성 20초 이상, 3개 구간 이상이 필요합니다.</p>}
        <details><summary>데이터 · 전체 학습 기록</summary>{project.sources.map((s,i) => <p key={i}>{s.name} · {minutes(s.duration)}</p>)}{project.runs.map(r => <div className="workshop-run" key={r.id}><span>{r.name} · {r.step || 0}/{r.steps}스텝 · {statusNames[r.status] || r.status}</span>{r.status === 'running' && <button onClick={() => void action(async () => {await request(`/training/${r.id}/stop`, post());})}>저장 후 중지</button>}</div>)}</details>
      </section>
    </>}
  </div>;
}
