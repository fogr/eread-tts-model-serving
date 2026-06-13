# app/schemas.py
"""Pydantic request/response models for the HTTP API. No model deps."""
from __future__ import annotations

from pydantic import BaseModel, Field


class SynthesizeRequest(BaseModel):
    text: str = Field(min_length=1)
    voice_id: str | None = None     # None -> service default voice
    speed: float = Field(default=1.0, gt=0)
    format: str = "wav"             # "wav" (PCM16) or "opus" (Ogg Opus, ~10x smaller)


class VoiceOut(BaseModel):
    id: str
    description: str


class ModelOut(BaseModel):
    model_version: str
    device: str
    backbone_repo: str


class HealthOut(BaseModel):
    status: str
    model_loaded: bool
