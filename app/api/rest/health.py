"""Health and readiness endpoints."""
from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


@router.get("/health", response_model=HealthResponse, tags=["ops"])
async def health() -> HealthResponse:
    from app.dependencies import is_model_loaded
    return HealthResponse(status="ok", model_loaded=is_model_loaded())


@router.get("/readiness", tags=["ops"])
async def readiness():
    from app.dependencies import is_model_loaded
    if not is_model_loaded():
        from fastapi import HTTPException
        raise HTTPException(status_code=503, detail="Model not yet loaded")
    return {"status": "ready"}
