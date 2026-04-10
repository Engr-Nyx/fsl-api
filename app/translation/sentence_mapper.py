"""Rule-based gloss sequence → Tagalog and English sentences.

FSL grammar notes encoded here:
  - Topic-Comment (TC) word order: TOPIC COMMENT, not SVO
  - WH-questions: WH-sign appears at end of clause; raised eyebrows (inferred
    from gloss presence, not real-time facial grammar here)
  - Yes/No questions: raised eyebrows at end → sentence ends with "?"
  - Negation: NEG / HINDI sign negates the verb
  - Tense is rarely marked; time adverbs (KAHAPON, BUKAS) carry temporal info
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from app.schemas.translation import SentenceOutput

# ── Gloss → Tagalog/English word lookup ───────────────────────────────────────

GLOSS_TO_TL: Dict[str, str] = {
    "KUMAIN": "kumain",
    "UMINOM": "uminom",
    "MATULOG": "matulog",
    "MAGLARO": "maglaro",
    "PAARALAN": "paaralan",
    "BAHAY": "bahay",
    "TUBIG": "tubig",
    "PAGKAIN": "pagkain",
    "OO": "oo",
    "HINDI": "hindi",
    "SAAN": "saan",
    "ANO": "ano",
    "SINO": "sino",
    "KAILAN": "kailan",
    "BAKIT": "bakit",
    "IKAW": "ikaw",
    "AKO": "ako",
    "SIYA": "siya",
    "NAMIN": "namin",
    "KAYO": "kayo",
    "MAGANDA": "maganda",
    "MABUTI": "mabuti",
    "SALAMAT": "salamat",
    "KAMUSTA": "kumusta",
    "PAALAM": "paalam",
    "NA": "na",
    "PA": "pa",
    "BA": "ba",
    "NAMAN": "naman",
    "KAHAPON": "kahapon",
    "NGAYON": "ngayon",
    "BUKAS": "bukas",
    "GUSTO": "gusto",
    "KAILANGAN": "kailangan",
    "MAHAL": "mahal",
}

GLOSS_TO_EN: Dict[str, str] = {
    "KUMAIN": "eat",
    "UMINOM": "drink",
    "MATULOG": "sleep",
    "MAGLARO": "play",
    "PAARALAN": "school",
    "BAHAY": "house",
    "TUBIG": "water",
    "PAGKAIN": "food",
    "OO": "yes",
    "HINDI": "no",
    "SAAN": "where",
    "ANO": "what",
    "SINO": "who",
    "KAILAN": "when",
    "BAKIT": "why",
    "IKAW": "you",
    "AKO": "I",
    "SIYA": "he/she",
    "NAMIN": "we",
    "KAYO": "you (plural)",
    "MAGANDA": "beautiful",
    "MABUTI": "good",
    "SALAMAT": "thank you",
    "KAMUSTA": "hello/how are you",
    "PAALAM": "goodbye",
    "NA": "already",
    "PA": "still",
    "BA": "?",
    "NAMAN": "also",
    "KAHAPON": "yesterday",
    "NGAYON": "now/today",
    "BUKAS": "tomorrow",
    "GUSTO": "want",
    "KAILANGAN": "need",
    "MAHAL": "love/expensive",
}

# ── WH-question glosses ───────────────────────────────────────────────────────
WH_GLOSSES = {"SAAN", "ANO", "SINO", "KAILAN", "BAKIT"}
YES_NO_MARKER = "BA"
NEG_GLOSSES = {"HINDI"}

# ── Known phrase patterns (gloss n-gram → Tagalog, English) ──────────────────
_PHRASE_TABLE: List[Tuple[Tuple[str, ...], str, str]] = [
    (("KAMUSTA", "IKAW"), "Kumusta ka?", "How are you?"),
    (("AKO", "MABUTI"), "Mabuti naman ako.", "I am fine."),
    (("SALAMAT", "NAMAN"), "Salamat din.", "Thank you too."),
    (("IKAW", "KUMAIN", "NA"), "Kumain ka na ba?", "Have you eaten already?"),
    (("AKO", "GUSTO", "TUBIG"), "Gusto ko ng tubig.", "I want water."),
    (("SAAN", "IKAW"), "Saan ka?", "Where are you?"),
    (("PAALAM",), "Paalam.", "Goodbye."),
    (("KAMUSTA",), "Kumusta?", "How are you?"),
    (("SALAMAT",), "Salamat.", "Thank you."),
]


def map_glosses_to_sentence(glosses: List[str]) -> SentenceOutput:
    """Convert a list of gloss labels to Tagalog and English sentences.

    Strategy (in order of priority):
      1. Full phrase-table match
      2. Sub-sequence phrase-table match (longest prefix wins)
      3. Grammar rule application (WH, Y/N, negation)
      4. Fallback: concatenate word-table translations
    """
    if not glosses:
        return SentenceOutput(tagalog="", english="")

    # 1 & 2 — phrase table lookup
    result = _lookup_phrase(glosses)
    if result:
        return result

    # 3 — grammar rules
    return _apply_grammar_rules(glosses)


# ── Internal helpers ──────────────────────────────────────────────────────────

def _lookup_phrase(glosses: List[str]) -> Optional[SentenceOutput]:
    """Return the longest matching phrase from the phrase table, or None."""
    gloss_tuple = tuple(glosses)
    best: Optional[Tuple[str, str]] = None
    best_len = 0

    for pattern, tl, en in _PHRASE_TABLE:
        if len(pattern) <= len(gloss_tuple) and gloss_tuple[: len(pattern)] == pattern:
            if len(pattern) > best_len:
                best = (tl, en)
                best_len = len(pattern)

    if best:
        return SentenceOutput(tagalog=best[0], english=best[1])
    return None


def _apply_grammar_rules(glosses: List[str]) -> SentenceOutput:
    tl_words: List[str] = []
    en_words: List[str] = []
    is_question = False
    is_negated = False

    for gloss in glosses:
        if gloss in NEG_GLOSSES:
            is_negated = True
            tl_words.append(GLOSS_TO_TL.get(gloss, gloss.lower()))
            en_words.append(GLOSS_TO_EN.get(gloss, gloss.lower()))
            continue
        if gloss == YES_NO_MARKER:
            is_question = True
            continue
        if gloss in WH_GLOSSES:
            is_question = True
            tl_words.insert(0, GLOSS_TO_TL.get(gloss, gloss.lower()))
            en_words.insert(0, GLOSS_TO_EN.get(gloss, gloss.lower()))
            continue
        tl_words.append(GLOSS_TO_TL.get(gloss, gloss.lower()))
        en_words.append(GLOSS_TO_EN.get(gloss, gloss.lower()))

    tl_sentence = " ".join(tl_words).capitalize()
    en_sentence = " ".join(en_words).capitalize()

    punct = "?" if is_question else "."
    if not tl_sentence.endswith((".", "?", "!")):
        tl_sentence += punct
    if not en_sentence.endswith((".", "?", "!")):
        en_sentence += punct

    return SentenceOutput(tagalog=tl_sentence, english=en_sentence)
