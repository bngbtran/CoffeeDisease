"""Request / response models (contract: docs/api/openapi.yaml)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from vision.schemas import Label, LabelScore

Route = Literal["symptom", "treatment", "general", "out_of_scope"]
Status = Literal["ok", "degraded", "down"]


class PredictionOut(BaseModel):
    label: Label
    label_vi: str
    confidence: float
    top_k: list[LabelScore]
    is_ood: bool
    heatmap_png: str | None = Field(None, description="base64 PNG (CAM heatmap)")
    model_version: str


class Citation(BaseModel):
    id: int
    title: str
    source: str
    url: str | None = None
    page: int | None = None
    status: str | None = None


class AdvisoryResponse(BaseModel):
    session_id: str
    trace_id: str
    route: Route
    answer: str
    citations: list[Citation]
    violations: list[str]
    needs_clarification: bool
    disclaimer: str | None = None


class DiagnoseResponse(AdvisoryResponse):
    prediction: PredictionOut


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    session_id: str | None = None


class FeedbackRequest(BaseModel):
    trace_id: str
    score: Literal[0, 1]
    comment: str | None = Field(None, max_length=1000)


class HealthResponse(BaseModel):
    status: Status
    components: dict[str, Status]
    version: str


class Error(BaseModel):
    code: str
    message: str
    trace_id: str | None = None
