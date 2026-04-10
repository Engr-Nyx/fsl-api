"""Per-WebSocket-connection state: frame queue, sliding window, gloss buffer."""
from __future__ import annotations

import asyncio
import base64
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Optional

import cv2
import numpy as np
import torch

from app.buffer.frame_queue import FrameQueue
from app.buffer.sliding_window import SlidingWindowBuffer
from app.config import Settings
from app.extraction.feature_builder import build_feature_vector
from app.extraction.mediapipe_extractor import extract_landmarks
from app.model.inference import predict_window
from app.schemas.inference import PartialResult, SignPrediction
from app.schemas.translation import SentenceOutput, TranslationResult
from app.translation.gloss_sequence import GlossBuffer
from app.translation.language_model import rewrite
from app.translation.sentence_mapper import map_glosses_to_sentence

if TYPE_CHECKING:
    from app.model.architecture.multi_branch_transformer import FSLTransformer
    from app.model.vocabulary import SignVocabulary

logger = logging.getLogger(__name__)

# Thread pool shared across all sessions for MediaPipe + inference work
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="fsl_worker")


class StreamSession:
    """Owns all state for a single WebSocket connection.

    Lifecycle:
        1. Client connects → ``StreamSession`` created.
        2. Client sends base64-encoded JPEG frames → ``push_frame()`` called.
        3. Background ``_consumer_loop`` extracts keypoints, runs inference,
           and sends ``PartialResult`` / ``TranslationResult`` back.
        4. Client disconnects → ``close()`` tears down resources.
    """

    def __init__(
        self,
        session_id: str,
        websocket,
        model: "FSLTransformer",
        vocabulary: "SignVocabulary",
        device: torch.device,
        settings: Settings,
    ) -> None:
        self.session_id = session_id
        self._ws = websocket
        self._model = model
        self._vocabulary = vocabulary
        self._device = device
        self._settings = settings

        self._frame_queue = FrameQueue(maxsize=60)
        self._window_buffer = SlidingWindowBuffer(
            window_size=settings.window_size,
            stride=settings.stride,
        )
        self._gloss_buffer = GlossBuffer(
            min_confidence=settings.min_confidence,
            pause_gap_ms=settings.pause_gap_ms,
        )
        self._frame_index: int = 0
        self._running: bool = False
        self._consumer_task: Optional[asyncio.Task] = None

    # ── Public API ────────────────────────────────────────────────────────────

    async def start(self) -> None:
        self._running = True
        self._consumer_task = asyncio.create_task(self._consumer_loop())
        logger.info("Session %s started", self.session_id)

    async def push_frame(self, raw_bytes: bytes) -> None:
        await self._frame_queue.put(raw_bytes)

    async def close(self) -> None:
        self._running = False
        if self._consumer_task:
            self._consumer_task.cancel()
            try:
                await self._consumer_task
            except asyncio.CancelledError:
                pass

        # Flush any remaining glosses
        remaining = self._gloss_buffer.flush()
        if remaining:
            await self._emit_final(remaining)

        logger.info(
            "Session %s closed — frames_dropped=%d",
            self.session_id,
            self._frame_queue.frames_dropped,
        )

    # ── Consumer loop ─────────────────────────────────────────────────────────

    async def _consumer_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while self._running:
            try:
                raw_bytes = await asyncio.wait_for(self._frame_queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                # Check for pause-triggered flush on silence
                flushed = self._gloss_buffer.flush()
                if flushed:
                    await self._emit_final(flushed)
                continue

            self._frame_queue.task_done()

            # Decode + extract in thread pool (MediaPipe is CPU-bound)
            feature_vec = await loop.run_in_executor(
                _executor,
                self._extract_feature_from_bytes,
                raw_bytes,
            )
            if feature_vec is None:
                continue

            # Sliding window
            window = self._window_buffer.push(feature_vec)
            if window is None:
                continue

            # Inference in thread pool (Torch forward pass)
            prediction: Optional[SignPrediction] = await loop.run_in_executor(
                _executor,
                predict_window,
                self._model,
                window,
                self._vocabulary,
                self._device,
                self._frame_index,
            )
            self._frame_index += 1

            if prediction is None:
                continue

            # Gloss buffer commit — may trigger flush
            flushed = self._gloss_buffer.commit(prediction)

            partial = PartialResult(
                frame_ts=int(time.time() * 1000),
                sign=prediction,
                sentence_so_far=" ".join(self._gloss_buffer.pending_glosses),
            )
            await self._ws.send_json(partial.model_dump())

            if flushed:
                await self._emit_final(flushed)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _extract_feature_from_bytes(self, raw_bytes: bytes) -> Optional[np.ndarray]:
        """Decode base64 JPEG → BGR → extract feature vector (blocking, runs in executor)."""
        try:
            # Accept raw JPEG bytes or base64-encoded JPEG
            try:
                img_data = base64.b64decode(raw_bytes)
            except Exception:
                img_data = raw_bytes

            nparr = np.frombuffer(img_data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if frame is None:
                return None

            raw = extract_landmarks(frame)
            fv = build_feature_vector(raw)
            return fv.data
        except Exception as exc:
            logger.debug("Frame decode/extract error: %s", exc)
            return None

    async def _emit_final(self, flushed) -> None:
        glosses = [g.gloss for g in flushed]
        confidence_avg = sum(g.confidence for g in flushed) / len(flushed)

        raw_sentence = map_glosses_to_sentence(glosses)
        sentence = await rewrite(raw_sentence, glosses)

        result = TranslationResult(
            glosses=glosses,
            translation=sentence,
            confidence_avg=round(confidence_avg, 4),
        )
        await self._ws.send_json(result.model_dump())
        logger.info(
            "Session %s — final: glosses=%s tl='%s'",
            self.session_id,
            glosses,
            sentence.tagalog,
        )
