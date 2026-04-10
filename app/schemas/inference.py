from __future__ import annotations

from pydantic import BaseModel, Field


class SignPrediction(BaseModel):
    gloss: str = Field(..., description="Predicted sign gloss label (e.g. KUMAIN)")
    confidence: float = Field(..., ge=0.0, le=1.0)
    frame_index: int = Field(..., description="Index of the last frame in the inference window")


class PartialResult(BaseModel):
    type: str = "partial"
    frame_ts: int = Field(..., description="Unix timestamp ms of the last processed frame")
    sign: SignPrediction
    sentence_so_far: str = ""


class FrameResult(BaseModel):
    frame_index: int
    sign: SignPrediction | None = None
    dropped: bool = False
