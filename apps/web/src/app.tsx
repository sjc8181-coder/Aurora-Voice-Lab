import {VoiceWorkshop} from './workshop';
import {createApiClient, isTransientNetworkError, RECONNECT_MESSAGE} from './api';
import React, { useCallback, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { AnalysisTools, BenchmarkPanel, ConversionPanel, TrainingPanel } from './extensions';
import { GpuPanel, ProjectPanel, type Compute } from './projects';

type Analysis = {duration:number; sample_rate:number; signal_score:number; rms_dbfs:number; clipping_ratio:number; silence_ratio:number; waveform:number[][]; warnings:string[]; segments:{start:number;end:number}[]; suggested_reference:{start:number;end:number}};
type Media = {id:string; name:string; kind:string; audio_url:string; analysis:Analysis};
type Voice = {id:string; name:string; language:string; reference_url:string; signal_score:number; version:number; consent_status:boolean; transcript:string};
type Model = {id:string; name:string; kind:string; installed:boolean; loaded:boolean; license:string; emotion_control:boolean};
type Metrics = {audio_seconds:number; inference_seconds:number; load_seconds:number; rtf:number; gpu_peak_gb:number|null; speaker_cosine:number|null; signal_score:number;asr_cer?:number;asr_wer?:number};
type Result = {id:string;text:string;voice_name:string;voice_id:string|null;model_id:string;audio_url:string;reference_url:string|null;analysis:Analysis;metrics:Metrics;created_at:string;warning?:string|null};
type Job = {id:string;kind:string;title:string;status:string;progress:number;phase:string;error?:string;result?:Media|Result;cancel_requested?:boolean;warning?:string|null};
type Status = {gpu:{name:string;total_mb:number;used_mb:number;utilization:number}|null;compute?:Compute;loaded_model:string|null;version:string;resources?:{commit_available_gb:number;physical_available_gb:number;data_free_gb:number;model_free_gb:number;data_directory:string;model_directory:string}};
type View = 'studio'|'voices'|'datasets'|'convert'|'training'|'jobs'|'models'|'benchmark'|'guide';
const names:Record<View,string> = {studio:'음성 스튜디오',voices:'보이스 라이브러리',datasets:'오디오 데이터',convert:'음성 · 가창 변환',training:'학습 스튜디오',jobs:'작업 내역',models:'모델 관리',benchmark:'결과 비교',guide:'사용 안내'};
const languageNames:Record<string,string> = {ko:'한국어',en:'English',ja:'日本語',zh:'中文'};
let sessionToken = '';
const api = createApiClient({getToken:()=>sessionToken, onNetworkError:()=>{
  window.dispatchEvent(new Event('aurora-server-disconnected'));
}});
const active = (job:Job) => ['queued','running'].includes(job.status);
const phaseNames:Record<string,string> = {queued:'순서 대기',starting:'작업 준비',downloading_model:'모델 다운로드 중',verifying_model:'모델 무결성 확인',loading_model:'모델을 GPU에 불러오는 중',encoding_voice:'목소리 특징 분석',decoding_audio:'오디오 추출',analyzing_audio:'오디오 분석',processing_audio:'속도 · 음높이 처리',measuring_result:'결과 측정',completed:'완료',cancelled:'취소됨',interrupted:'앱 종료로 중단',failed:'실패'};
function phase(job:Job) { return job.status==='completed'?'완료':job.phase?.startsWith('generating:') ? `문장 생성 ${job.phase.split(':')[1]}` : job.phase?.startsWith('training:')?`학습 중 ${job.phase.split(':')[1]}` : ({transcribing:'대사 · 음높이 분석',diarizing:'화자별 구간 분류',separating_vocals:'보컬과 반주 분리',converting_voice:'목소리 변환',mixing_mastering:'믹싱 · 출력',loading_training_models:'학습 모델 준비'} as Record<string,string>)[job.phase] || phaseNames[job.phase] || job.phase || phaseNames[job.status]; }
const seconds = (n:number) => `${Math.floor(n/60)}:${String(Math.floor(n%60)).padStart(2,'0')}`;
function Icon({name}:{name:string}) {
  const paths:Record<string,React.ReactNode> = {
    studio:<><path d="M5 8v8m4-12v16m6-13v10m4-8v6"/></>,
    voices:<><circle cx="12" cy="7" r="3"/><path d="M5 21v-3a7 7 0 0 1 14 0v3"/></>,
    datasets:<><path d="M3 7h7l2 2h9v11H3zM3 7V4h7l2 3"/></>,
    jobs:<><circle cx="12" cy="12" r="9"/><path d="M12 6v6l4 2"/></>,
    models:<><path d="m12 2 9 5-9 5-9-5 9-5Zm-9 10 9 5 9-5M3 17l9 5 9-5"/></>,
    benchmark:<><path d="M5 20V10m7 10V4m7 16v-7M2 21h20"/></>,
    guide:<><circle cx="12" cy="12" r="9"/><path d="M9 8a3 3 0 0 1 6 0c0 2-3 2-3 5m0 3v1"/></>,
  };
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name] || paths.studio}</svg>;
}
function Waveform({analysis}:{analysis:Analysis}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(()=>{
    const el=canvas.current;if(!el)return;
    const render=()=>{
      const w=el.clientWidth,h=el.clientHeight,dpr=window.devicePixelRatio||1;
      el.width=w*dpr;el.height=h*dpr;
      const c=el.getContext('2d');if(!c)return;c.scale(dpr,dpr);c.clearRect(0,0,w,h);
      c.strokeStyle='#d5ddd5';c.beginPath();c.moveTo(0,h/2);c.lineTo(w,h/2);c.stroke();
      const data=analysis.waveform;const peak=Math.max(0.1,...data.map(p=>Math.max(Math.abs(p[0]),Math.abs(p[1]))));
      c.strokeStyle='#366e61';c.lineWidth=Math.max(1,w/data.length*.7);c.beginPath();
      data.forEach((p,i)=>{const x=i/data.length*w;c.moveTo(x,h/2-p[0]/peak*h*.42);c.lineTo(x,h/2-p[1]/peak*h*.42)});c.stroke();
    };
    const observer=new ResizeObserver(render);observer.observe(el);render();return()=>observer.disconnect();
  },[analysis]);
  return <canvas className="waveform" ref={canvas} aria-label={`실제 오디오 파형, ${seconds(analysis.duration)}`} role="img"/>;
}
function Player({result}:{result:Result}) {
  const original=useRef<HTMLAudioElement>(null),generated=useRef<HTMLAudioElement>(null);
  const switchPlayer=(toOriginal:boolean)=>{
    const from=toOriginal?generated.current:original.current, to=toOriginal?original.current:generated.current;
    if(!to||!from)return;from.pause();to.currentTime=Math.min(from.currentTime,Number.isFinite(to.duration)?to.duration:from.currentTime);void to.play().catch(()=>{});
  };
  return <div className="result-player">
    <div className="result-heading"><span className="eyebrow">GENERATED AUDIO</span><span className="badge">{result.analysis.sample_rate/1000} kHz · 24-bit</span></div>
    {result.warning&&<p className="help-text" role="status">{result.warning}</p>}
    <Waveform analysis={result.analysis}/>
    <audio controls preload="metadata" src={result.audio_url} ref={generated} aria-label="생성 음성 재생"/>
    {result.reference_url&&<details className="comparison"><summary>원본 목소리와 비교</summary><audio controls preload="metadata" src={result.reference_url} ref={original} aria-label="원본 참조 음성 재생"/><div className="button-row"><button onClick={()=>switchPlayer(true)}>같은 재생 위치에서 원본 듣기</button><button onClick={()=>switchPlayer(false)}>생성 음성으로 전환</button></div><small>문장과 길이가 다른 경우 같은 위치의 발음이 일치하지 않을 수 있습니다.</small></details>}
    <div className="metric-row"><div><b>{result.metrics.audio_seconds.toFixed(1)}s</b><span>오디오 길이</span></div><div><b>{result.metrics.inference_seconds.toFixed(1)}s</b><span>생성 시간</span></div><div><b>{result.metrics.rtf.toFixed(2)}×</b><span>RTF · 낮을수록 빠름</span></div></div>
    <div className="button-row export-row"><a className="button primary" href={`${result.audio_url}?download=true`}>WAV 저장</a><a className="button" href={`${result.audio_url}?format=flac&download=true`}>FLAC 저장</a><a className="text-link" href={`${result.audio_url}?format=json&download=true`}>생성 기록 JSON</a></div>
  </div>;
}
function App() {
  const [view,setView]=useState<View>('studio'),[status,setStatus]=useState<Status|null>(null),[models,setModels]=useState<Model[]>([]),[voices,setVoices]=useState<Voice[]>([]),[media,setMedia]=useState<Media[]>([]),[results,setResults]=useState<Result[]>([]),[jobs,setJobs]=useState<Job[]>([]);
  const [error,setError]=useState(''),[notice,setNotice]=useState(''),[connected,setConnected]=useState(false),[busy,setBusy]=useState(false),[uploading,setUploading]=useState(false);
  const [connectionIssue,setConnectionIssue]=useState('');
  const showError=useCallback((message:string)=>{
    if(isTransientNetworkError(message)){setConnected(false);setConnectionIssue(RECONNECT_MESSAGE);return;}
    setError(message);
  },[]);
  const [text,setText]=useState('안녕하세요. 오로라 보이스 랩입니다.\n당신의 이야기를, 당신만의 목소리로 전해 보세요.');
  const [language,setLanguage]=useState('ko'),[voiceId,setVoiceId]=useState(''),[modelId,setModelId]=useState('qwen-custom'),[speed,setSpeed]=useState(1),[pitch,setPitch]=useState(0),[gain,setGain]=useState(0),[pause,setPause]=useState(250),[instruction,setInstruction]=useState(''),[seed,setSeed]=useState(42),[normalize,setNormalize]=useState(true);
  const [selectedResult,setSelectedResult]=useState<Result|null>(null),[selectedMedia,setSelectedMedia]=useState<Media|null>(null),[voiceDialog,setVoiceDialog]=useState(false);
  const [voiceName,setVoiceName]=useState('내 목소리'),[referenceStart,setReferenceStart]=useState(0),[referenceEnd,setReferenceEnd]=useState(10),[transcript,setTranscript]=useState(''),[rightsNote,setRightsNote]=useState('본인이 녹음한 음성'),[consent,setConsent]=useState(false),[singleSpeaker,setSingleSpeaker]=useState(false);
  const [trainingConsent,setTrainingConsent]=useState(false);
  const [memorySafe,setMemorySafe]=useState(true);
  const fileInput=useRef<HTMLInputElement>(null),dialog=useRef<HTMLDialogElement>(null);
  const refresh=useCallback(async()=>{
    const [s,m,v,d,r,j]=await Promise.all([api<Status>('/status'),api<Model[]>('/models'),api<Voice[]>('/voices'),api<Media[]>('/media'),api<Result[]>('/results'),api<Job[]>('/jobs')]);
    setStatus(s);setModels(m);setVoices(v);setMedia(d);setSelectedMedia(previous=>d.find(item=>item.id===previous?.id)||previous);setResults(r);setSelectedResult(previous=>r.find(item=>item.id===previous?.id)||previous);setJobs(j);setConnected(true);setConnectionIssue('');setError(previous=>isTransientNetworkError(previous)?'':previous);
  },[]);
  useEffect(()=>{const disconnected=()=>{setConnected(false);setConnectionIssue(RECONNECT_MESSAGE)};window.addEventListener('aurora-server-disconnected',disconnected);return()=>window.removeEventListener('aurora-server-disconnected',disconnected)},[]);
  useEffect(()=>{let stopped=false;let timer:ReturnType<typeof setTimeout>;
    const boot=async()=>{try{const s=await api<{token:string}>('/session');sessionToken=s.token;await refresh();}catch(e){if(!stopped){setConnected(false);showError(String(e))}}if(!stopped)timer=setTimeout(boot,4000)};
    void boot();return()=>{stopped=true;clearTimeout(timer)};
  },[refresh]);
  useEffect(()=>{if(voiceDialog)dialog.current?.showModal();else dialog.current?.close()},[voiceDialog]);
  useEffect(()=>{if(!notice)return;const t=setTimeout(()=>setNotice(''),6500);return()=>clearTimeout(t)},[notice]);
  const run=async(fn:()=>Promise<void>)=>{setError('');setBusy(true);try{await fn();await refresh()}catch(e){showError(e instanceof Error?e.message:String(e))}finally{setBusy(false)}};
  const waitForJob=async(id:string):Promise<Job>=>{for(;;){await new Promise(r=>setTimeout(r,1500));const job=await api<Job>('/jobs/'+id);if(!active(job)){if(job.status!=='completed')throw new Error(job.error||phase(job));return job}}};
  const openVoice=(item:Media)=>{setSelectedMedia(item);const range=item.analysis.suggested_reference;setReferenceStart(range.start);setReferenceEnd(Math.min(item.analysis.duration,Math.max(range.start+3,range.end)));setTranscript('');setConsent(false);setSingleSpeaker(false);setTrainingConsent(false);setVoiceDialog(true)};
  const upload=async(file:File)=>{setUploading(true);setError('');try{const form=new FormData();form.append('file',file);const job=await api<Job>('/media',{method:'POST',body:form});setNotice('파일을 분석하고 있습니다. 작업 내역에서 진행 상태를 볼 수 있습니다.');setView('datasets');const finished=await waitForJob(job.id);await refresh();const item=finished.result as Media;setSelectedMedia(item);setNotice('분석을 마쳤습니다. 한 사람의 목소리 구간을 선택해 등록하세요.')}catch(e){showError(e instanceof Error?e.message:String(e))}finally{setUploading(false);if(fileInput.current)fileInput.current.value=''}};
  const model=models.find(m=>m.id===modelId),running=jobs.filter(active),latest=selectedResult||results[0];
  const selectVoice=(id:string)=>{setVoiceId(id);setModelId(id?'qwen-base':'qwen-custom');setInstruction('')};
  const createVoice=async(e:React.FormEvent)=>{e.preventDefault();if(!selectedMedia)return;await run(async()=>{const voice=await api<Voice>('/voices',{method:'POST',body:JSON.stringify({name:voiceName,media_id:selectedMedia.id,start:referenceStart,end:referenceEnd,language,transcript,consent,single_speaker:singleSpeaker,rights_note:rightsNote,model_training_allowed:trainingConsent})});selectVoice(voice.id);setVoiceDialog(false);setTrainingConsent(false);setView('studio');setNotice('목소리를 등록했습니다. 참조 음성을 사용하는 즉시 복제 방식입니다.')})};
  const generate=async(e:React.FormEvent)=>{e.preventDefault();await run(async()=>{await api<Job>('/generate',{method:'POST',body:JSON.stringify({text,model_id:modelId,voice_id:voiceId||null,language,speed,pitch,gain_db:gain,pause_ms:pause,instruction,seed,normalize,memory_safe:memorySafe})});setNotice('음성 생성을 시작했습니다. 완성되면 오른쪽에 결과가 나타납니다.');setSelectedResult(null)})};
  return <div className="shell">
    <aside className="sidebar"><a className="brand" href="#" onClick={e=>{e.preventDefault();setView('studio')}}><span className="brand-mark">a</span><span>AURORA<small>VOICE LAB / 02</small></span></a>
      <div className="workspace-label">PERSONAL SOUND STUDIO</div><nav aria-label="주 메뉴">{(Object.keys(names) as View[]).map(key=><button key={key} className={view===key?'nav-item selected':'nav-item'} onClick={()=>setView(key)}><Icon name={key}/><span>{names[key]}</span>{key==='jobs'&&running.length>0&&<b className="nav-count">{running.length}</b>}</button>)}</nav>
      <div className="local-card"><span className="status-dot"/><b>LOCAL PROCESSING</b><p>오디오는 이 컴퓨터에서 처리됩니다.</p><small>모델 설치 시에만 다운로드</small></div><div className="sidebar-footer">AURORA / {status?.version||'0.2.1'}<span>Made for your voice.</span></div>
    </aside>
    <main className="main"><header className="topbar"><span className="breadcrumb">WORKSPACE <span>/</span> {names[view]}</span><div className="connection"><i className={connected?'online':'offline'}/>{connected?'로컬 연결됨':'서버 연결 중'}</div></header>
      <div className="content"><div className="page-heading"><div><span className="eyebrow">YOUR VOICE. YOUR STORY.</span><h1>{view==='studio'?<>목소리에 담는 <em>당신의 이야기.</em></>:names[view]}</h1><p>{view==='studio'?'한 줄의 문장이, 나만의 목소리가 되는 공간.':'음성 작업에 필요한 파일과 기록을 한곳에서 관리하세요.'}</p></div><button className="button dark" onClick={()=>fileInput.current?.click()} disabled={uploading}>{uploading?'분석 중…':'+ 오디오 가져오기'}</button></div>
      <input ref={fileInput} type="file" hidden accept=".wav,.flac,.mp3,.m4a,.aac,.ogg,.opus,.mp4,.mov,.mkv,.webm,.avi" onChange={e=>{const f=e.target.files?.[0];if(f)void upload(f)}}/>
      {error&&<div className="alert error" role="alert"><span>{error}</span><button aria-label="오류 알림 닫기" onClick={()=>setError('')}>닫기</button></div>}
      {connectionIssue&&<div className="alert notice" role="status" aria-live="polite"><span>{connectionIssue}</span></div>}
      {notice&&<div className="alert notice" role="status">{notice}</div>}
      <GpuPanel request={api} compute={status?.compute} gpu={status?.gpu||null} onNotice={setNotice} onError={showError}/>
      {status?.resources&&<div className="info-banner"><b>시스템 메모리 여유 {status.resources.commit_available_gb.toFixed(1)} GB · 작업 저장 공간 {status.resources.data_free_gb.toFixed(1)} GB</b><span>GPU 메모리와 별도로 확인합니다. 저장 위치: {status.resources.data_directory}</span></div>}
      {view==='studio'&&<>
        <div className="studio-grid"><section className="composer panel"><div className="section-title"><h2>텍스트를 음성으로</h2><span className="step-number">01 / COMPOSE</span></div><form onSubmit={generate}>
          <div className="two-cols"><label>목소리<select value={voiceId} onChange={e=>selectVoice(e.target.value)}><option value="">기본 스튜디오 음성</option>{voices.filter(v=>v.consent_status).map(v=><option key={v.id} value={v.id}>{v.name} · v{v.version}</option>)}</select></label><label>언어<select value={language} onChange={e=>setLanguage(e.target.value)}>{Object.entries(languageNames).map(([k,n])=><option value={k} key={k}>{n}</option>)}</select></label></div>
          <label className="script-label" htmlFor="script">읽을 문장<span>{text.length.toLocaleString()} / 3,000</span></label><textarea id="script" className="script" value={text} onChange={e=>setText(e.target.value)} maxLength={3000} required placeholder="목소리로 전하고 싶은 이야기를 적어 주세요."/>
          <div className="script-note"><span>문장별 자동 분할 · 문장 사이 쉼 추가</span><button type="button" className="text-link" onClick={()=>setText('2026년, 새로운 목소리의 시작입니다.\nAI 기술과 함께 15kg의 상자도 가볍게 느껴집니다.\n오늘도 즐거운 하루 보내세요!')}>한국어 테스트 문장</button></div>
          <div className="model-select"><label>생성 모델<select value={modelId} onChange={e=>{setModelId(e.target.value);setInstruction('')}}>{models.filter(m=>m.kind===(voiceId?'clone':'preset')).map(m=><option key={m.id} value={m.id}>{m.name}{m.installed?'':' · 설치 필요'}</option>)}</select></label>{!model?.installed&&<div className="inline-hint">선택한 모델을 먼저 설치해 주세요. <button type="button" className="text-link" onClick={()=>setView('models')}>모델 관리 열기</button></div>}</div>
          <label className="check"><input type="checkbox" checked={memorySafe} onChange={e=>setMemorySafe(e.target.checked)}/>메모리 보호: 부족할 때 1.7B 대신 같은 종류의 0.6B 사용</label>
          <details className="advanced"><summary>세부 조절 <span>속도 · 음높이 · 스타일</span></summary><div className="control-grid"><label>속도 <b>{speed.toFixed(2)}×</b><input type="range" min="0.7" max="1.4" step="0.05" value={speed} onChange={e=>setSpeed(+e.target.value)}/></label><label>음높이 <b>{pitch>0?'+':''}{pitch} st</b><input type="range" min="-6" max="6" step="1" value={pitch} onChange={e=>setPitch(+e.target.value)}/></label><label>출력 게인 <b>{gain} dB</b><input type="range" min="-12" max="6" step="1" value={gain} onChange={e=>setGain(+e.target.value)}/></label><label>문장 사이 쉼 <b>{pause} ms</b><input type="range" min="0" max="2000" step="50" value={pause} onChange={e=>setPause(+e.target.value)}/></label></div><small>속도와 음높이는 생성 후 DSP 처리입니다. 큰 변경은 음질에 영향을 줄 수 있습니다.</small><label className="spaced">감정 · 스타일 지시<input value={instruction} onChange={e=>setInstruction(e.target.value)} disabled={!model?.emotion_control} placeholder={model?.emotion_control?'예: 차분하고 따뜻한 목소리로 말해 주세요.':'1.7B Expressive Voices에서 지원'} maxLength={300}/></label><label className="spaced">재현용 시드<input type="number" value={seed} min="0" max="2147483000" onChange={e=>setSeed(+e.target.value)}/></label><label className="check"><input type="checkbox" checked={normalize} onChange={e=>setNormalize(e.target.checked)}/>한국어 약어·단위 읽기 정리</label></details>
          <div className="generate-footer"><span>24-bit WAV & FLAC<br/><small>이 컴퓨터에서 생성</small></span><button className="button primary generate" disabled={busy||!connected||!model?.installed||!text.trim()} type="submit">음성 생성 <span>→</span></button></div>
        </form></section>
        <section className="listening panel"><div className="section-title"><h2>리스닝 룸</h2><span className="step-number">02 / LISTEN</span></div>{running.length>0&&<div className="running-card"><div><span className="pulse"/><b>{phase(running[running.length-1])}</b></div><progress value={running[running.length-1].progress} max="100"/><small>첫 생성은 모델을 불러오는 시간이 추가됩니다.</small><button className="text-link" onClick={()=>setView('jobs')}>작업 상태 보기</button></div>}
          {latest?<><p className="result-caption">{latest.voice_name} <span>{new Date(latest.created_at).toLocaleTimeString('ko-KR',{hour:'2-digit',minute:'2-digit'})}</span></p><Player result={latest}/><p className="result-text">“{latest.text.slice(0,200)}”</p></>:<div className="empty-listening"><div className="sound-sculpture"><i/><i/><i/><i/><i/><i/><i/><i/><i/></div><h3>첫 번째 목소리를 기다립니다.</h3><p>문장을 입력하고 생성해 보세요.<br/>완성된 오디오를 여기서 듣고 저장할 수 있습니다.</p><span className="label-pill">READY WHEN YOU ARE</span></div>}
          <div className="machine-strip"><span className="status-dot"/><div><b>{status?.gpu?.name||'CPU 모드'}</b><small>{status?.gpu?`${(status.gpu.used_mb/1024).toFixed(1)} / ${(status.gpu.total_mb/1024).toFixed(0)} GB GPU 메모리`:'CUDA GPU가 감지되지 않았습니다.'}</small></div><span className="machine-icon">LOCAL</span></div>
        </section></div>
        <section className="recent-section"><div className="section-title"><h2>최근 작업</h2><span>{results.length} RECORDINGS</span></div>{results.length?<div className="recent-list">{results.slice(0,6).map((r,i)=><button className="recent-row" key={r.id} onClick={()=>setSelectedResult(r)}><span className="track-number">{String(i+1).padStart(2,'0')}</span><div><b>{r.text.slice(0,48)}</b><small>{r.voice_name} · {r.model_id}</small></div><span>{seconds(r.metrics.audio_seconds)}</span><span className="play-mark">▷</span></button>)}</div>:<p className="empty-line">생성한 음성은 자동으로 저장되며, 이곳에서 다시 열 수 있습니다.</p>}</section>
      </>}
      {view==='voices'&&<div className="card-grid">{voices.map(v=><article className="voice-card panel" key={v.id}><div className="voice-avatar">{v.name.slice(0,1)}</div><span className="badge">v{v.version} · {languageNames[v.language]}</span><h2>{v.name}</h2><p>참조 음성 복제 · 신호 상태 {v.signal_score}/100</p><audio controls preload="none" src={v.reference_url} aria-label={`${v.name} 참조 음성`}/><div className="button-row"><button className="button primary" disabled={!v.consent_status} onClick={()=>{selectVoice(v.id);setView('studio')}}>{v.consent_status?'이 목소리로 생성':'사용 권한 철회됨'}</button>{v.consent_status&&<button className="text-link" onClick={()=>void run(async()=>{await api('/voices/'+v.id+'/revoke',{method:'POST'});setNotice('사용 권한을 철회했습니다. 이 프로필로 새 음성을 생성할 수 없습니다.')})}>권한 철회</button>}</div></article>)}<button className="add-card" onClick={()=>fileInput.current?.click()}><span>+</span><h3>새 목소리 등록</h3><p>권한이 있는 한 사람의 목소리<br/>3~30초의 깨끗한 녹음</p></button></div>}
      {view==='datasets'&&<div className="data-layout"><section className="panel"><div className="section-title"><h2>가져온 오디오</h2><span>250 MB / 최대 30분</span></div><div className="dropzone" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();const f=e.dataTransfer.files[0];if(f&&!uploading)void upload(f)}}><button className="text-link" onClick={()=>fileInput.current?.click()}>파일을 끌어 놓거나 클릭해 가져오기</button><small>WAV · FLAC · MP3 · M4A · 영상 파일</small></div>{media.filter(m=>m.kind==='upload').map(m=><button className={`dataset-row ${selectedMedia?.id===m.id?'chosen':''}`} key={m.id} onClick={()=>setSelectedMedia(m)}><Icon name="datasets"/><span><b>{m.name}</b><small>{seconds(m.analysis.duration)} · 신호 상태 {m.analysis.signal_score}/100</small></span></button>)}</section><section className="panel">{selectedMedia?<><h2>{selectedMedia.name}</h2><Waveform analysis={selectedMedia.analysis}/><audio controls src={selectedMedia.audio_url}/><div className="metric-row"><div><b>{selectedMedia.analysis.signal_score}</b><span>신호 상태 / 100</span></div><div><b>{(selectedMedia.analysis.silence_ratio*100).toFixed(0)}%</b><span>낮은 레벨 구간</span></div><div><b>{(selectedMedia.analysis.clipping_ratio*100).toFixed(2)}%</b><span>클리핑</span></div></div><p className="help-text">신호 상태는 음량·무음·클리핑을 측정한 참고 점수입니다. 화자 구분, 발음 정확도, 자연스러움 점수가 아닙니다.</p><p className="help-text">자동 감지 구간 {selectedMedia.analysis.segments.length}개. 여러 사람이 말한다면 아래에서 한 사람의 구간을 직접 선택해 주세요.</p><button className="button primary" onClick={()=>openVoice(selectedMedia)} disabled={selectedMedia.analysis.duration<3}>이 오디오로 목소리 등록</button></>:<div className="empty-block"><Icon name="datasets"/><h3>분석할 오디오를 선택하세요.</h3><p>영상은 오디오를 자동 추출합니다.</p></div>}</section></div>}
      {view==='models'&&<><div className="info-banner"><b>내 컴퓨터에 설치되는 음성 모델</b><span>처음 한 번 다운로드한 뒤에는 오디오를 외부로 보내지 않고 생성합니다. 0.6B는 가볍고, 1.7B는 더 많은 메모리를 사용합니다.</span></div><div className="card-grid">{models.map(m=><article className="model-card panel" key={m.id}><div className="model-top"><Icon name="models"/><span className={`badge ${m.installed?'green':''}`}>{m.loaded?'GPU에 로드됨':m.installed?'설치됨':'설치 필요'}</span></div><h2>{m.name}</h2><p>{m.kind==='clone'?'등록한 참조 음성을 사용해 새 문장을 생성합니다.':'한국어 Sohee, 영어 Ryan 등 기본 음성을 사용합니다.'}</p><dl><div><dt>라이선스</dt><dd>{m.license}</dd></div><div><dt>한국어 · 영어 · 일본어 · 중국어</dt><dd>지원</dd></div><div><dt>감정 지시</dt><dd>{m.emotion_control?'지원':'지원하지 않음'}</dd></div><div><dt>다운로드 크기</dt><dd>{m.id.includes('hq')?'약 4.5 GB':'약 2.1 GB'}</dd></div></dl><div className="button-row"><button className="button primary" disabled={busy||running.some(j=>j.kind==='model_install'&&j.title===m.name)} onClick={()=>void run(async()=>{await api('/models/'+m.id+'/install',{method:'POST'});setNotice('모델 다운로드를 시작했습니다. 작업 내역에서 확인하세요.')})}>{m.installed?'다시 설치':'모델 설치'}</button>{m.installed&&<button className="button" onClick={()=>void run(async()=>{await api('/models/'+m.id+'/verify',{method:'POST'});setView('jobs')})}>파일 검증</button>}</div></article>)}</div><button className="button spaced" onClick={()=>void run(async()=>{await api('/models/unload',{method:'POST'});setNotice('진행 중인 작업이 끝나면 GPU 메모리를 해제합니다.')})}>모델 메모리 해제</button></>}
      {view==='jobs'&&<section className="panel"><div className="section-title"><h2>작업 기록</h2><span>GPU 작업은 순서대로 실행됩니다.</span></div>{jobs.length?jobs.map(j=><article className="job-row" key={j.id}><div className={`job-indicator ${j.status}`}/><div className="job-body"><b>{j.title}</b><span>{phase(j)}{j.cancel_requested?' · 취소 요청됨':''}</span>{active(j)&&<progress value={j.progress} max="100"/>}{j.error&&<p className="job-error">{j.error}</p>}{j.warning&&<p className="help-text">{j.warning}</p>}</div>{active(j)&&<button className="button" disabled={j.cancel_requested} onClick={()=>void run(async()=>{await api('/jobs/'+j.id+'/cancel',{method:'POST'})})}>취소</button>}<span className="job-progress">{j.progress}%</span></article>):<div className="empty-block"><h3>아직 실행한 작업이 없습니다.</h3></div>}</section>}
      {view==='benchmark'&&<BenchmarkPanel results={results} request={api} onSelect={r=>{setSelectedResult(r);setView('studio')}} onNotice={setNotice} onError={showError}/>}
      {view==='guide'&&<section className="guide panel"><span className="eyebrow">START SOMETHING THAT SOUNDS LIKE YOU.</span><h2>처음이라면, 이렇게 시작하세요.</h2><ol><li><b>기본 음성으로 먼저 생성하기</b><p>모델 관리에서 0.6B Studio Voices를 설치하세요. 음성 스튜디오에서 기본 스튜디오 음성을 선택하고 문장을 입력한 뒤 생성합니다.</p></li><li><b>내 목소리 등록하기</b><p>오디오 가져오기로 본인 또는 동의를 확보한 사람의 녹음을 넣으세요. 오디오 데이터에서 한 사람만 말하는 3~30초 구간을 선택합니다. 정확한 녹음 대사를 함께 입력하면 참조 정보가 더 풍부해집니다.</p></li><li><b>새 문장을 내 목소리로 생성하기</b><p>0.6B Voice Clone을 설치하고, 등록한 목소리를 선택하세요. 생성 결과를 원본과 비교한 뒤 WAV 또는 FLAC로 저장합니다.</p></li><li><b>품질을 높이기</b><p>음악·잔향·클리핑이 적고 발음이 명료한 녹음을 사용하세요. 여유 메모리가 있다면 1.7B Studio Clone과 같은 문장으로 비교해 보세요. 큰 음높이 변경은 피하고 원본 녹음의 스타일을 활용하세요.</p></li></ol><div className="info-banner"><b>현재 제공되는 기능</b><span>로컬 TTS, 참조 음성 복제, 다국어, 음성 버전 보관, 신호 분석, 모델 검증, 작업 기록, 파형 비교, WAV·FLAC 출력. 즉시 복제는 모델 파라미터를 학습시키는 미세조정과 다릅니다.</span></div><p className="help-text">자동 대사 인식·화자 구간 분류, Seed-VC 말소리·가창 변환, Demucs 커버, 체크포인트 재개가 포함된 변환 모델 미세조정을 제공합니다. 실시간 마이크 변환과 TTS 모델 미세조정은 이 버전에서 제공하지 않습니다. 일반 사람 목소리의 자연스러움·유사도는 별도 청취 검증이 필요합니다.</p><p className="help-text">종료: 실행파일의 제어 창에서 앱 종료를 누르세요. 브라우저 탭을 닫는 것만으로는 로컬 서버가 종료되지 않습니다.</p></section>}
      {view==='datasets'&&selectedMedia&&<section className="panel spaced"><AnalysisTools item={selectedMedia} request={api} onNotice={setNotice} onError={showError}/></section>}
      {view==='convert'&&<ConversionPanel request={api} media={media} voices={voices} onNotice={setNotice} onError={showError}/>}
      {view==='training'&&<><VoiceWorkshop request={api} media={media} voices={voices} onNotice={setNotice} onError={showError}/><details className="panel spaced"><summary>기존 개별 데이터셋 · 학습 기록 열기</summary><TrainingPanel request={api} media={media} voices={voices} onNotice={setNotice} onError={showError}/></details></>}
      <footer className="content-footer"><span>AURORA VOICE LAB</span><span>Sound stays here. Creativity goes everywhere.</span></footer>
      </div>
    </main>
    <dialog ref={dialog} onCancel={()=>setVoiceDialog(false)} className="voice-dialog"><form onSubmit={createVoice}><div className="section-title"><h2>나만의 목소리 등록</h2><button type="button" className="text-link" onClick={()=>setVoiceDialog(false)}>닫기</button></div><p>한 사람의 목소리만 담긴 깨끗한 3~30초 구간을 선택하세요.</p>{selectedMedia&&<audio controls src={selectedMedia.audio_url}/>}
      <label>목소리 이름<input value={voiceName} onChange={e=>setVoiceName(e.target.value)} maxLength={80} required/></label><div className="two-cols"><label>시작 (초)<input type="number" min="0" step="0.01" value={referenceStart} onChange={e=>setReferenceStart(+e.target.value)} required/></label><label>끝 (초)<input type="number" min="3" step="0.01" value={referenceEnd} onChange={e=>setReferenceEnd(+e.target.value)} required/></label></div><label>선택 구간의 정확한 대사 (선택)<textarea rows={3} value={transcript} onChange={e=>setTranscript(e.target.value)} placeholder="선택한 구간에서 실제로 말한 내용만 입력하세요." maxLength={2000}/></label><label>사용 권한 근거<input value={rightsNote} onChange={e=>setRightsNote(e.target.value)} required maxLength={1000}/></label><label className="check"><input type="checkbox" checked={consent} onChange={e=>setConsent(e.target.checked)} required/>본인 음성이거나, 사용·복제에 필요한 명시적 동의를 확보했습니다.</label><label className="check"><input type="checkbox" checked={singleSpeaker} onChange={e=>setSingleSpeaker(e.target.checked)} required/>선택한 구간에 학습 대상 한 사람의 목소리만 있습니다.</label><label className="check"><input type="checkbox" checked={trainingConsent} onChange={e=>setTrainingConsent(e.target.checked)}/>이 목소리의 모델 학습도 허용합니다. (선택)</label><p className="help-text">공개된 음성이라는 이유만으로 복제 권한이 생기지는 않습니다.</p><button className="button primary full-width" type="submit" disabled={busy||!consent||!singleSpeaker}>{busy?'등록 중…':'목소리 등록'}</button>

    </form></dialog>
  </div>;
}
createRoot(document.getElementById('root')!).render(<App/>);
