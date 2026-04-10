"""Async-safe frame queue bridging WebSocket receive → MediaPipe extraction."""
from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)


class FrameQueue:
    """Bounded asyncio.Queue with a back-pressure drop strategy.

    When the queue is full, the *oldest* frame is discarded (not the newest)
    so the consumer always sees the most recent frames.

    Args:
        maxsize: Maximum number of raw frames to hold in the queue.
    """

    def __init__(self, maxsize: int = 60) -> None:
        self._queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=maxsize)
        self._frames_dropped: int = 0

    async def put(self, raw_frame: bytes) -> None:
        if self._queue.full():
            try:
                self._queue.get_nowait()  # discard oldest
                self._frames_dropped += 1
                if self._frames_dropped % 10 == 0:
                    logger.warning("Frame queue full — %d frames dropped so far", self._frames_dropped)
            except asyncio.QueueEmpty:
                pass
        await self._queue.put(raw_frame)

    async def get(self) -> bytes:
        return await self._queue.get()

    def task_done(self) -> None:
        self._queue.task_done()

    @property
    def qsize(self) -> int:
        return self._queue.qsize()

    @property
    def frames_dropped(self) -> int:
        return self._frames_dropped
