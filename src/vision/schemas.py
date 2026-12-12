"""Shared result schema of the Vision module (used by the API and the Advisory graph)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Label = Literal["healthy", "rust", "miner", "phoma", "cercospora", "unknown"]


class LabelScore(BaseModel):
    label: Label
    score: float = Field(ge=0, le=1)


class LeafPrediction(BaseModel):
    """Diagnosis of one leaf found by the leaf detector (multi-leaf photos)."""

    box: tuple[int, int, int, int] = Field(description="x0, y0, x1, y1 in pixels of the (EXIF-rotated) image")
    detector_score: float = Field(ge=0, le=1)
    label: Label
    confidence: float = Field(ge=0, le=1)
    top_k: list[LabelScore]
    is_ood: bool
    also_present: list[Label] = Field(
        default_factory=list,
        description="Other diseases the multi-label model also sees on the leaf (p >= 0.5); empty otherwise",
    )


class DiseasePrediction(BaseModel):
    label: Label
    confidence: float = Field(ge=0, le=1, description="Calibrated probability of the top class")
    top_k: list[LabelScore]
    is_ood: bool = Field(description="Image is probably not a coffee leaf / unusable")
    also_present: list[Label] = Field(
        default_factory=list,
        description="Other diseases the multi-label model also sees on the leaf (p >= 0.5); empty otherwise",
    )
    heatmap_png: bytes | None = None
    model_version: str
    leaves: list[LeafPrediction] = Field(
        default_factory=list,
        description="One entry per leaf when the photo shows several leaves; empty for a single-leaf photo",
    )
    image_size: tuple[int, int] | None = Field(None, description="width, height the boxes refer to")
