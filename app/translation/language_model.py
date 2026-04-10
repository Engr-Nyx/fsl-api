"""Optional LLM post-processing to rewrite rule-based output into fluent text.

Controlled by the ``ENABLE_LLM_REWRITE`` environment variable.  When disabled,
calls to ``rewrite()`` return the input unchanged.
"""
from __future__ import annotations

import logging
from typing import Optional

import httpx

from app.config import get_settings
from app.schemas.translation import SentenceOutput

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a Filipino Sign Language (FSL) translation assistant.
You receive a raw, gloss-ordered FSL translation in Tagalog and English and must
rewrite both into natural, fluent sentences suitable for display to a hearing user.
Preserve the meaning exactly. Respond only with JSON:
{"tagalog": "...", "english": "..."}"""


async def rewrite(
    raw: SentenceOutput,
    glosses: list[str],
) -> SentenceOutput:
    """Rewrite rule-based output using an LLM if enabled, else return as-is."""
    settings = get_settings()
    if not settings.enable_llm_rewrite or not settings.llm_api_key:
        return raw

    prompt = (
        f"Glosses: {' '.join(glosses)}\n"
        f"Raw Tagalog: {raw.tagalog}\n"
        f"Raw English: {raw.english}\n"
        "Rewrite into fluent Tagalog and English."
    )

    try:
        import json

        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": settings.llm_api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": settings.llm_model,
                    "max_tokens": 256,
                    "system": _SYSTEM_PROMPT,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            response.raise_for_status()
            text = response.json()["content"][0]["text"]
            data = json.loads(text)
            return SentenceOutput(tagalog=data["tagalog"], english=data["english"])
    except Exception as exc:
        logger.warning("LLM rewrite failed (%s) — falling back to rule-based output", exc)
        return raw
