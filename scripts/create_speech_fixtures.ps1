$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$fixtureDir = Join-Path (Split-Path $PSScriptRoot -Parent) 'data\fixtures'
New-Item -ItemType Directory -Force -Path $fixtureDir | Out-Null
$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $speaker.SelectVoice('Microsoft Heami Desktop')
    $speaker.Rate = 0
    $speaker.SetOutputToWaveFile((Join-Path $fixtureDir 'speaker-a.wav'))
    $speaker.Speak('안녕하세요. 이것은 오로라 보이스 랩의 자동 시험용 합성 음성입니다. 실제 사람이 녹음한 음성이 아닙니다. 서로 다른 화자의 목소리를 구분하고 오디오 처리 과정을 점검합니다.')
    $speaker.SetOutputToNull()
    $speaker.SelectVoice('Microsoft Zira Desktop')
    $speaker.SetOutputToWaveFile((Join-Path $fixtureDir 'speaker-b.wav'))
    $speaker.Speak('Hello. This is a synthetic voice created on this computer for software testing. No real person is being impersonated. We are checking speaker separation, audio processing, and the creation of a voice dataset.')
    $speaker.SetOutputToNull()
    $speaker.SelectVoice('Microsoft Heami Desktop')
    $speaker.SetOutputToWaveFile((Join-Path $fixtureDir 'training-source.wav'))
    $parts = 1..60 | ForEach-Object { "이것은 $_ 번째 연습 문장입니다. 오늘은 조용한 작업실에서 새로운 음성 기술을 시험하고 있습니다. 창문 밖으로 따뜻한 햇살이 들어옵니다. 서로 다른 문장과 숫자를 읽으며 발음과 억양을 확인합니다. 여러분 모두 편안한 하루 보내세요." }
    $speaker.Speak(($parts -join ' '))
    $speaker.SetOutputToNull()
    Write-Output 'Synthetic Windows speech fixtures created.'
} finally { $speaker.Dispose() }
