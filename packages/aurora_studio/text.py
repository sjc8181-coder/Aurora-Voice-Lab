from __future__ import annotations

import re


def normalize_text(text: str, korean: bool = True) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    if korean:
        for word, spoken in {"AI": "에이아이", "TTS": "티티에스", "GPU": "지피유", "CPU": "씨피유", "API": "에이피아이"}.items():
            text = re.sub(r"(?<![A-Za-z])" + word + r"(?![A-Za-z])", spoken, text)
        for unit, spoken in {"kg": "킬로그램", "km": "킬로미터", "cm": "센티미터", "mm": "밀리미터", "GB": "기가바이트"}.items():
            text = re.sub(r"(?<=\d)\s*" + unit + r"\b", spoken, text)
    return text.strip()


def split_sentences(text: str, limit: int = 180) -> list[str]:
    pieces = re.split(r"(?<=[.!?。！？])\s*|\n+", text)
    result: list[str] = []
    for piece in pieces:
        piece = piece.strip()
        while len(piece) > limit:
            boundary = piece.rfind(" ", 0, limit + 1)
            if boundary < limit // 3:
                boundary = limit
            result.append(piece[:boundary].strip())
            piece = piece[boundary:].strip()
        if piece:
            result.append(piece)
    return result
