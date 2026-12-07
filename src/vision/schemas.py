"""Shared result schema of the Vision module (used by the API and the Advisory graph)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Label = Literal["healthy", "rust", "miner", "phoma", "cercospora", "unknown"]


class LabelScore(BaseModel):
    label: Label
    score: float = Field(ge=0, le=1)


class DiseasePrediction(BaseModel):
    label: Label
    confidence: float = Field(ge=0, le=1, description="Calibrated probability of the top class")
    top_k: list[LabelScore]
    is_ood: bool = Field(description="Image is probably not a coffee leaf / unusable")
    heatmap_png: bytes | None = None
    model_version: str
