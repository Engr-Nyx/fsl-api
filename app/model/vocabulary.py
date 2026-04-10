"""Sign vocabulary: bidirectional mapping between integer indices and gloss labels."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional


class SignVocabulary:
    UNKNOWN = "<UNK>"
    BLANK = "<BLANK>"  # CTC blank token, reserved at index 0

    def __init__(self, index_to_gloss: Dict[int, str]) -> None:
        self._i2g: Dict[int, str] = index_to_gloss
        self._g2i: Dict[str, int] = {v: k for k, v in index_to_gloss.items()}

    # ── Construction ──────────────────────────────────────────────────────────

    @classmethod
    def from_file(cls, path: Path) -> "SignVocabulary":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # JSON keys are strings; cast to int
        return cls({int(k): v for k, v in data.items()})

    @classmethod
    def from_gloss_list(cls, glosses: List[str]) -> "SignVocabulary":
        """Build from an ordered list of gloss strings (index 0 = BLANK)."""
        mapping = {0: cls.BLANK}
        for i, g in enumerate(glosses, start=1):
            mapping[i] = g
        return cls(mapping)

    # ── Accessors ─────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._i2g)

    def index_to_gloss(self, idx: int) -> str:
        return self._i2g.get(idx, self.UNKNOWN)

    def gloss_to_index(self, gloss: str) -> int:
        return self._g2i.get(gloss, self._g2i.get(self.UNKNOWN, -1))

    def gloss_exists(self, gloss: str) -> bool:
        return gloss in self._g2i

    @property
    def num_classes(self) -> int:
        return len(self._i2g)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._i2g, f, ensure_ascii=False, indent=2)

    # ── Sample / stub vocabulary for development ──────────────────────────────

    @classmethod
    def stub(cls) -> "SignVocabulary":
        """Minimal vocabulary for running without a trained model."""
        glosses = [
            "KUMAIN", "UMINOM", "MATULOG", "MAGLARO", "PAARALAN",
            "BAHAY", "TUBIG", "PAGKAIN", "OO", "HINDI",
            "SAAN", "ANO", "SINO", "KAILAN", "BAKIT",
            "IKAW", "AKO", "SIYA", "NAMIN", "KAYO",
            "MAGANDA", "MABUTI", "SALAMAT", "KAMUSTA", "PAALAM",
        ]
        return cls.from_gloss_list(glosses)
