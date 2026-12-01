"""Pydantic models for speech endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SpeakRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Text (letters, words or sentence) to synthesize.",
        examples=["HELLO"],
    )
