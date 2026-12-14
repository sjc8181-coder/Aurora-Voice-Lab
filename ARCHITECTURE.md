# ARCHITECTURE.md

작성일: 2026-09-11 (KST)

## 1) Repository + Environment 확인 결과

- 프로젝트 초기 상태: 대상 디렉터리(`files-pasted-by-the-user-role`) 내 실 작업물 없음 (`work`, `outputs`만 존재)
- OS: Windows
- Python: 3.13.0
- Node: 24.19.0
- FFmpeg: WinGet 설치 경로 존재(`...Gyan.FFmpeg...\\ffmpeg.exe`)지만 PATH 미등록
- Torch: 미설치(ML 추론 스택은 현재 미구현)

## 2) 모델 토너먼트 후보

| Model | Purpose | Quality | Korean | Emotion | Singing | Zero-shot | Fine-tuning | Realtime | VRAM | License | Maintained |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CosyVoice 3.0 | TTS + VC | 높은 품질, 다중 지표 기준 state-of-the-art 주장 (공식 README) | 지원(9개 주요 언어 + 중국어 방언) | 지시어 기반 제어(instruct) | 아카이브에 voice conversion 모델 포함 | 다국어 zero-shot | 지원(학습/파인튜닝 파이프라인 존재) | 스트리밍 추론 모드 명시 (150ms 목표) | 공개 미정 (300M/500M급 모델군) | Apache 2.0 | 활발 |
| F5-TTS | TTS (flow matching) | Fluent/Faithful, 여러 README에서 품질 높은 zero-shot 성능 언급 | 다국어 계열 체크포인트 존재(영어/중국어 중심 + 일부 다국어) | 제한적 | 직접 singing 기능 없음(확장 필요) | 지원(참조 음성 기반) | 지원 | 제한적 | `>8GB`(초기 요구) | MIT / 일부 체크포인트는 CC-BY-NC 표기 존재 | 활발 |
| Fish Speech (S2) | TTS + zero-shot/few-shot | 최신 버전에서 감정/음성 품질 강조 | 다국어(한국어 포함) | 정서 제어 지향 | 제한적 | 지원 | fine-tune 지원 | 미공개(추정 보통) | 약 24GB(공식 install 문서) | Fish Audio Research License(상업 이용 별도) | 활성 |
| OpenVoice (MyShell) | Voice clone TTS | 빠른 적합도 실험 모델(클론 중심) | 다국어 / accent 처리 | 스타일 제어 언급 | 지원 불명확 | 지원 | 제한적 | 미공개 | MIT (`setup.py` 메타데이터) | 중간 |
| Seed-VC | VC / SVC / zero-shot | seed 기반 고유 화자 보존, zero-shot VC/SVC 언급 | 다국어 중심 미공개 | 미공개 | singing 지원 | 예(1~30초) | 제한적(소량 미세 조정) | 실시간 지원 명시 | 미공개 | GPL-3.0 | 중간 |
| Retrieval-based Voice Conversion (RVC) | VC | 오픈 생태계에서 실사용성 높음 | 다국어 의존하지 않음 | 미공개 | 일부 설정에서 SVC 활용 | 일부 zero-shot 워크플로우 가능 | 광범위 학습 파이프라인 | 실시간 데모 사용 사례 존재 | 미공개 | MIT | 가장 활발 |
| WhisperX | ASR + word-level alignment | 높은 실용성(멀티모달 alignment) | 지원 언어 폭 넓음 | N/A | N/A | N/A | N/A | N/A | 미공개 | Apache/OSS(공식 저장소) | 활발 |
| pyannote-audio | diarization | 공개 SOTA 레퍼런스 파이프라인 | 다국어 | N/A | N/A | N/A | N/A | N/A | N/A (PyTorch 의존) | Apache  | 활발 |
| Demucs | source separation | vocals/instruments 분리 성능 높음 | N/A | N/A | N/A | N/A | N/A | inference 실시간 아님 | 미공개(모델별) | MIT 계열 | 활발 |

## 3) 이번 MVP에서의 기본 Architecture 선택

### 채택: `Model Adapter + Tournament` + `Capability Registry`

- `BaseVoiceEngine` / `SourceAdapter` / `FeatureExtractor` 인터페이스를 고정하고
  실제 모델은 어댑터 플러그인으로 분리.
- 초기 런타임은 **로컬 즉시 실행성** 우선:
  - 음성 업로드 파이프라인: `SourceAdapter -> AudioPreprocessor -> Manifest`
  - 목소리 프로필: `ProfileManager`
  - 추론: `TTSEngine` 인터페이스
- 1차 즉시 실행 엔진은 `pyttsx3`(로컬 TTS)을 사용해 API 동작 보장.
  - 이후 동일 인터페이스로 CosyVoice/F5/Fish/Seed-VC/RVC를 교체하거나 병렬 채택 가능.

### 이유

- 현재 환경에서 즉시 실행 가능한 최소 경로 확보가 우선.
- 이후 품질 기준 충족 시 고급 모델들을 단계적으로 교체 가능.
- Windows 환경 및 FFmpeg 미설치 상태를 고려해 결함 구간을 명확히 에러 핸들링.
- 동의정보, 품질 점수, 작업 이력 기록을 기본 스키마에 우선 반영하여 규정 요건과 호환성 확보.

## 4) 공통 인터페이스

```text
BaseVoiceEngine
  load(), unload(), train(), fine_tune(), infer(), convert(), evaluate(), export(), get_capabilities()
```

```text
TTSEngine
VCEngine
SVCEngine
MusicEngine
```

## 5) 데이터/연산 플로우 (MVP)

```text
POST /voices
  └─ SourceAdapter (upload)
      └─ Preprocessing (검증+정규화+manifest)
          └─ Profile Manager (동의/메타/품질 저장)

POST /tts/generate
  └─ TTS Registry (pyttsx3 기본)
      └─ 출력 wav 저장 + 생성 메타 반환
```

## 6) 다음 단계 (예정)

1. `GET /runtime` API로 하드웨어/의존성/실행환경 상태를 노출하는 진단 계층 운영
2. CosyVoice 300M/0.5B 어댑터 연결
3. WhisperX + pyannote-audio 파이프라인 연결(ASR+alignment+diarization)
4. Demucs 기반 source separation pipeline 연결
5. Seed-VC / RVC VC 어댑터 추가
6. SONG COVER pipeline의 `vocals->SVC->mix` 단계 추가
