"""POST /interpret/upload — FSL interpretation from an uploaded video file."""
from __future__ import annotations

import asyncio
import logging
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, UploadFile, File, Depends
from fastapi.responses import JSONResponse

from app.buffer.sliding_window import SlidingWindowBuffer
from app.config import Settings, get_settings
from app.dependencies import get_device, get_model, get_vocabulary
from app.extraction.feature_builder import build_feature_vector
from app.extraction.mediapipe_extractor import close_thread_holistic, extract_landmarks
from app.model.inference import batch_predict
from app.schemas.translation import VideoTranslationResponse
from app.translation.language_model import rewrite
from app.translation.sentence_mapper import map_glosses_to_sentence

logger = logging.getLogger(__name__)
router = APIRouter()
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="video_worker")

ALLOWED_CONTENT_TYPES = {"video/mp4", "video/quicktime", "video/x-msvideo", "video/webm"}


@router.post("/interpret/upload", response_model=VideoTranslationResponse)
async def upload_video(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
) -> VideoTranslationResponse:
    """Accept an MP4 (or compatible) video, extract FSL signs, return translation.

    The video is processed frame-by-frame in a background thread pool.
    Temporal windows are extracted at the configured stride and batched for
    efficient GPU inference.
    """
    # ── Input validation ──────────────────────────────────────────────────────
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type '{file.content_type}'. Expected MP4 or compatible.",
        )

    content = await file.read()
    if len(content) > settings.max_video_size_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum size of {settings.max_video_size_mb} MB.",
        )

    # ── Save temp file ────────────────────────────────────────────────────────
    settings.temp_upload_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = settings.temp_upload_dir / f"{uuid.uuid4()}.mp4"
    try:
        tmp_path.write_bytes(content)
        del content  # release memory

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            _executor,
            _process_video,
            tmp_path,
            settings,
        )
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    # ── Optional LLM rewrite ──────────────────────────────────────────────────
    refined = await rewrite(result.translation, result.glosses)
    result.translation = refined

    return result


def _process_video(video_path: Path, settings: Settings) -> VideoTranslationResponse:
    """Blocking video processing (runs in thread pool executor)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise HTTPException(status_code=422, detail="Could not open video file.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    feature_vectors: list[np.ndarray] = []
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            raw = extract_landmarks(frame)
            fv = build_feature_vector(raw)
            feature_vectors.append(fv.data)
            frame_idx += 1
    finally:
        cap.release()
        close_thread_holistic()

    if not feature_vectors:
        return VideoTranslationResponse(
            filename=video_path.name,
            total_frames=0,
            fps=fps,
            glosses=[],
            translation=map_glosses_to_sentence([]),
            confidence_avg=0.0,
        )

    sequence = np.stack(feature_vectors)  # (N, 468)

    # Extract strided windows
    buf = SlidingWindowBuffer(window_size=settings.window_size, stride=settings.stride)
    windows = buf.extract_windows_from_sequence(sequence)

    if not windows:
        return VideoTranslationResponse(
            filename=video_path.name,
            total_frames=total_frames,
            fps=fps,
            glosses=[],
            translation=map_glosses_to_sentence([]),
            confidence_avg=0.0,
        )

    import torch
    model = get_model()
    vocabulary = get_vocabulary()
    device = get_device()

    predictions = batch_predict(model, windows, vocabulary, device)

    # Deduplicate consecutive identical predictions
    glosses: list[str] = []
    confidences: list[float] = []
    for pred in predictions:
        if pred is None:
            continue
        if pred.confidence < settings.min_confidence:
            continue
        if not glosses or glosses[-1] != pred.gloss:
            glosses.append(pred.gloss)
            confidences.append(pred.confidence)

    sentence = map_glosses_to_sentence(glosses)
    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

    return VideoTranslationResponse(
        filename=video_path.name,
        total_frames=total_frames,
        fps=fps,
        glosses=glosses,
        translation=sentence,
        confidence_avg=round(avg_conf, 4),
    )
