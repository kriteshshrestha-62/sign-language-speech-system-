"""Pydantic models for recognition endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.config import settings


class PredictRequest(BaseModel):
    landmarks: list[float] = Field(
        ...,
        min_length=settings.feature_count,
        max_length=settings.feature_count,
        description=(
            "Flattened hand landmark vector: 21 MediaPipe points x (x, y, z)."
        ),
        examples=[[0.0] * settings.feature_count],
    )


class PredictResponse(BaseModel):
    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    confident: bool


class ModelStatus(BaseModel):
    loaded: bool
    model_path: str
    labels: list[str] = []
