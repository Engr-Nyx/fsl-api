"""Accumulate and deduplicate sign predictions into a gloss sequence."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

from app.schemas.inference import SignPrediction


@dataclass
class CommittedGloss:
    gloss: str
    confidence: float
    timestamp_ms: int


class GlossBuffer:
    """Deduplicates consecutive same-sign predictions and detects signing pauses.

    Rules:
      1. A gloss is only appended if it differs from the last committed gloss
         *or* if a pause longer than ``pause_gap_ms`` has elapsed (allowing
         deliberate repeated signs).
      2. When ``flush()`` is called (or the pause threshold is exceeded) the
         accumulated gloss list is returned and the buffer is cleared.

    Args:
        min_confidence:  Predictions below this threshold are ignored.
        pause_gap_ms:    Milliseconds of silence that triggers an automatic flush.
        max_glosses:     Flush automatically after this many distinct glosses.
    """

    def __init__(
        self,
        min_confidence: float = 0.60,
        pause_gap_ms: int = 800,
        max_glosses: int = 20,
    ) -> None:
        self._min_confidence = min_confidence
        self._pause_gap_ms = pause_gap_ms
        self._max_glosses = max_glosses
        self._glosses: List[CommittedGloss] = []
        self._last_commit_ts: Optional[int] = None

    def commit(self, prediction: SignPrediction) -> Optional[List[CommittedGloss]]:
        """Accept a sign prediction.

        Returns the flushed gloss list if a pause was detected, else None.
        """
        if prediction.confidence < self._min_confidence:
            return self._check_pause()

        now_ms = int(time.time() * 1000)
        is_repeat = (
            self._glosses
            and self._glosses[-1].gloss == prediction.gloss
        )
        pause_elapsed = (
            self._last_commit_ts is not None
            and (now_ms - self._last_commit_ts) >= self._pause_gap_ms
        )

        if not is_repeat or pause_elapsed:
            self._glosses.append(
                CommittedGloss(
                    gloss=prediction.gloss,
                    confidence=prediction.confidence,
                    timestamp_ms=now_ms,
                )
            )
            self._last_commit_ts = now_ms

        # Auto-flush if max reached
        if len(self._glosses) >= self._max_glosses:
            return self.flush()

        return None

    def flush(self) -> Optional[List[CommittedGloss]]:
        """Drain and return all accumulated glosses.  Returns None if empty."""
        if not self._glosses:
            return None
        result = list(self._glosses)
        self._glosses.clear()
        self._last_commit_ts = None
        return result

    def _check_pause(self) -> Optional[List[CommittedGloss]]:
        if not self._glosses or self._last_commit_ts is None:
            return None
        now_ms = int(time.time() * 1000)
        if (now_ms - self._last_commit_ts) >= self._pause_gap_ms:
            return self.flush()
        return None

    @property
    def pending_glosses(self) -> List[str]:
        return [g.gloss for g in self._glosses]

    @property
    def avg_confidence(self) -> float:
        if not self._glosses:
            return 0.0
        return sum(g.confidence for g in self._glosses) / len(self._glosses)
