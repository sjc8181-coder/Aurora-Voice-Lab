# Song cover

Import a rights-cleared local source, register an authorized target voice, select `노래 전체 -> 보컬 분리 -> 커버`, and run. The adapter invokes Demucs, the Seed-VC F0-conditioned singing path, RMVPE and BigVGAN. Output records are converted vocal, instrumental, mixed cover and peak-normalized master, each with WAV/FLAC and provenance.

The import retains a 48 kHz stereo intermediate for separation; analysis and references use 24 kHz mono. Output sample rate follows the selected model (singing path 44.1 kHz). Original stereo backing is mixed with the converted mono vocal. Key changes apply to the backing too. Automatic key uses reference/source median F0, bounded to +/-12 semitones, not harmonic analysis.

The chain preserves timing and pitch only to the extent the models succeed. Separation artifacts, octave errors, different singer ranges, sibilants and sustained high notes may degrade results. The lightweight master is not a loudness-standard compliant professional mastering suite. RTF includes preparation/separation/conversion for extension jobs, unlike TTS inference-only RTF.

Automated checks use project-generated material, not copyrighted commercial songs. Real singer quality, perceptual pitch accuracy and mix preference remain unmeasured. Real-time microphone conversion is not exposed by this version.
