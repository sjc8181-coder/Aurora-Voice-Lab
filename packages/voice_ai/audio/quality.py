"""Very lightweight quality checks for a normalized waveform."""

from __future__ import annotations

import numpy as np


def waveform_quality_score(samples: np.ndarray, sample_rate: int) -> float:
    if samples.size == 0:
        return 0.0

    x = np.asarray(samples, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)

    amplitude = np.abs(x)
    clipping_ratio = float(np.mean(amplitude >= 0.995))
    silence_ratio = float(np.mean(amplitude < 1e-4))

    # Estimate RMS and relative SNR as simple proxy
    rms = float(np.sqrt(np.mean(x * x)))
    noise = float(np.sqrt(np.mean(x[amplitude < np.percentile(amplitude, 20)] ** 2)) + 1e-8)
    snr_db = 20.0 * np.log10((rms + 1e-8) / noise) if noise > 0 else 100.0

    # Penalize heavy clipping and silence
    score = 100.0
    score -= min(60.0, clipping_ratio * 80.0)
    score -= min(30.0, silence_ratio * 100.0)
    score = max(0.0, min(100.0, score))
    score = (score * 0.6) + min(40.0, snr_db)
    return float(round(max(0.0, min(100.0, score)), 2))
