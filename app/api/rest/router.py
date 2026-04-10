from fastapi import APIRouter

from app.api.rest import health, upload

router = APIRouter()
router.include_router(health.router)
router.include_router(upload.router)
