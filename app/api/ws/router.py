"""WebSocket endpoint: WS /ws/stream"""
from __future__ import annotations

import uuid

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.api.ws.session import StreamSession
from app.dependencies import get_device, get_model, get_vocabulary
from app.config import get_settings

router = APIRouter()


@router.websocket("/ws/stream")
async def stream_endpoint(websocket: WebSocket) -> None:
    """Real-time FSL interpretation over WebSocket.

    Protocol:
        Client → Server: binary messages containing base64-encoded JPEG frames.
        Server → Client: JSON ``PartialResult`` after each inference window.
        Server → Client: JSON ``TranslationResult`` when a sign pause is detected.

    The client should send frames at the capture rate (e.g. 30fps).  The server
    processes them at the strided window rate and responds asynchronously.
    """
    await websocket.accept()
    session_id = str(uuid.uuid4())
    settings = get_settings()

    session = StreamSession(
        session_id=session_id,
        websocket=websocket,
        model=get_model(),
        vocabulary=get_vocabulary(),
        device=get_device(),
        settings=settings,
    )
    await session.start()

    try:
        while True:
            raw = await websocket.receive_bytes()
            await session.push_frame(raw)
    except WebSocketDisconnect:
        pass
    finally:
        await session.close()
