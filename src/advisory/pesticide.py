"""Rule-based pesticide checker: only active ingredients permitted for coffee may appear in an answer."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz import fuzz

from advisory.text import normalize, sentences


@dataclass(frozen=True)
class Ingredient:
    name: str
    aliases: tuple[str, ...]
    status: str  # allowed_coffee | banned

    @property
    def terms(self) -> tuple[str, ...]:
        return tuple(normalize(t) for t in (self.name, *self.aliases) if t)


def load_pesticides(path: str | Path) -> list[Ingredient]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        return [
            Ingredient(
                r["active_ingredient"].strip(),
                tuple(a.strip() for a in r["aliases"].split("|") if a.strip()),
                r["status"].strip(),
            )
            for r in csv.DictReader(f)
        ]


# Generic chemical-name endings, used to catch active ingredients missing from the list.
_UNKNOWN_AI = re.compile(
    r"\b[a-z][a-z-]{2,}(?:conazole|conazol|strobin|thrin|phos|fos|carb|mectin|cloprid|thoxam|fenone|dazim)\b"
)


_NEGATION = re.compile(r"\b(bi cam|da bi cam|danh muc cam|khong (duoc )?(dung|su dung)|bi loai khoi)\b")


@dataclass
class CheckResult:
    text: str
    violations: list[str]
    mentioned_allowed: list[str]


class PesticideChecker:
    def __init__(self, ingredients: list[Ingredient], threshold: int = 90) -> None:
        self.ingredients = ingredients
        self.threshold = threshold
        self.known_terms = {t for ing in ingredients for t in ing.terms}

    def find(self, text: str) -> list[Ingredient]:
        norm = normalize(text)
        found = []
        for ing in self.ingredients:
            for term in ing.terms:
                if len(term) <= 4:
                    hit = re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", norm) is not None
                else:
                    hit = term in norm or fuzz.partial_ratio(term, norm) >= self.threshold
                if hit:
                    found.append(ing)
                    break
        return found

    def unknown(self, text: str) -> list[str]:
        norm = normalize(text)
        return sorted(
            {m for m in _UNKNOWN_AI.findall(norm) if not any(m in t or t in m for t in self.known_terms)}
        )

    def check(self, answer: str) -> CheckResult:
        """Drop every sentence that recommends a banned or unlisted active ingredient.

        Sentences that mention a banned ingredient only to warn against it ("không dùng ...", "đã bị cấm")
        are kept.
        """
        kept, violations, allowed = [], [], []
        for line in answer.split("\n"):
            out_sents = []
            for sent in sentences(line) or [line]:
                if _NEGATION.search(normalize(sent)):
                    out_sents.append(sent)
                    continue
                bad = [i.name for i in self.find(sent) if i.status != "allowed_coffee"] + self.unknown(sent)
                if bad:
                    violations.extend(bad)
                    continue
                allowed.extend(i.name for i in self.find(sent) if i.status == "allowed_coffee")
                out_sents.append(sent)
            if out_sents or not line.strip():
                kept.append(" ".join(out_sents))
        return CheckResult("\n".join(kept).strip(), sorted(set(violations)), sorted(set(allowed)))
