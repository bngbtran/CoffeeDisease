"""Vietnamese text helpers."""

from __future__ import annotations

import re
import unicodedata

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def strip_accents(text: str) -> str:
    """'Bệnh gỉ sắt' -> 'benh gi sat' (lower-case, đ -> d)."""
    text = text.lower().replace("đ", "d")
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", strip_accents(text)).strip()


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(re.sub(r"\s+", " ", text).strip()) if s.strip()]
