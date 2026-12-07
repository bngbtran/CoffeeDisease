"""Question router (rule-based, accent-insensitive). An LLM router can be plugged in via ``Advisor``."""

from __future__ import annotations

import re
from typing import Literal

from advisory.text import normalize

Route = Literal["symptom", "treatment", "general", "out_of_scope"]

_KEYWORDS: dict[str, tuple[str, ...]] = {
    "treatment": (
        "thuoc",
        "phun",
        "xit",
        "tri",
        "xu ly",
        "phong tru",
        "chua",
        "lieu",
        "cach ly",
        "hoat chat",
        "dieu tri",
        "diet",
        "khac phuc",
        "lam sao het",
        "lam gi",
        "nen lam",
    ),
    "symptom": (
        "trieu chung",
        "dau hieu",
        "nhan biet",
        "benh gi",
        "bi gi",
        "la bi",
        "dom",
        "vang la",
        "vet",
        "nguyen nhan",
        "tai sao",
        "vi sao",
        "la sao",
        "chan doan",
        "bot mau",
        "la kho",
        "rung la",
    ),
    "general": (
        "bon phan",
        "phan bon",
        "tuoi",
        "tia canh",
        "che bong",
        "giong",
        "thu hoach",
        "dat",
        "cham soc",
        "trong moi",
        "tai canh",
        "ra hoa",
        "dai rung",
        "chan gio",
    ),
}

# Words that place a question inside the product's scope (coffee growing, plant health).
_IN_SCOPE = (
    "ca phe",
    "cafe",
    "coffee",
    "la",
    "cay",
    "benh",
    "sau",
    "nam",
    "vuon",
    "ri sat",
    "gi sat",
    "mat cua",
    "phoma",
    "duc la",
    "ve bua",
    "cercospora",
    "rust",
    "miner",
    "hat",
    "qua",
    "canh",
    "re",
    "goc",
)

# Topics that are about coffee but outside the product (market, prices, trading...).
_OFF_TOPIC = (
    "gia",
    "bao nhieu tien",
    "thi truong",
    "chung khoan",
    "ty gia",
    "mua ban",
    "thu mua",
    "xuat khau",
    "dau tu",
    "bong da",
    "chinh tri",
    "thoi tiet hom nay",
    "quan ca phe",
    "pha ca phe",
    "uong ca phe",
)

DISEASE_TERMS: dict[str, tuple[str, ...]] = {
    "rust": ("gi sat", "ri sat", "rust", "hemileia", "bot mau vang cam", "bot vang cam"),
    "cercospora": ("mat cua", "cercospora", "dom nau tam xam"),
    "phoma": ("phoma", "kho dau canh", "chay mep la"),
    "miner": ("duc la", "ve bua", "miner", "leucoptera", "sau duc"),
}


def _has(text: str, terms: tuple[str, ...]) -> bool:
    return any(re.search(rf"(?<![a-z]){re.escape(t)}(?![a-z])", text) for t in terms)


def detect_disease(question: str) -> str | None:
    norm = normalize(question)
    for disease, terms in DISEASE_TERMS.items():
        if _has(norm, terms):
            return disease
    return None


def route_question(question: str, has_image_context: bool = False) -> Route:
    norm = normalize(question)
    in_scope = has_image_context or _has(norm, _IN_SCOPE) or any(_has(norm, k) for k in _KEYWORDS.values())
    if not in_scope:
        return "out_of_scope"
    plant_health = (
        detect_disease(question) or _has(norm, _KEYWORDS["treatment"]) or _has(norm, _KEYWORDS["symptom"])
    )
    if _has(norm, _OFF_TOPIC) and not plant_health:
        return "out_of_scope"
    for route in ("treatment", "symptom", "general"):
        if _has(norm, _KEYWORDS[route]):
            return route  # type: ignore[return-value]
    return "symptom" if has_image_context or detect_disease(question) else "general"
