from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class SentenceOutput(BaseModel):
    tagalog: str
    english: str


class TranslationResult(BaseModel):
    type: str = "final"
    glosses: List[str] = Field(default_factory=list)
    translation: SentenceOutput
    confidence_avg: float = Field(..., ge=0.0, le=1.0)


class VideoTranslationResponse(BaseModel):
    filename: str
    total_frames: int
    fps: float
    glosses: List[str]
    translation: SentenceOutput
    confidence_avg: float
