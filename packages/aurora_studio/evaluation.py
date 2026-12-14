from __future__ import annotations

import re
import unicodedata
from typing import Sequence, TypeVar

T = TypeVar('T')


def edit_distance(reference: Sequence[T], hypothesis: Sequence[T]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for index, left in enumerate(reference, 1):
        current = [index]
        for col, right in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[col] + 1, previous[col-1] + (left != right)))
        previous = current
    return previous[-1]


def intelligibility(reference: str, hypothesis: str) -> dict[str, float | str]:
    clean = lambda text: re.sub(r'[^\w\s]', '', unicodedata.normalize('NFC', text).lower()).strip()
    reference, hypothesis = clean(reference), clean(hypothesis)
    chars, prediction = ''.join(reference.split()), ''.join(hypothesis.split())
    words, predicted_words = reference.split(), hypothesis.split()
    return {'asr_cer': round(edit_distance(chars, prediction) / max(1, len(chars)), 4),
            'asr_wer': round(edit_distance(words, predicted_words) / max(1, len(words)), 4),
            'method': 'Whisper-small ASR proxy; NFC/lowercase, punctuation removed, CER excludes spaces. ASR mistakes affect the score.'}
