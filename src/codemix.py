"""Code-mixing measurements computed from word-level language tags.
"""

from __future__ import annotations

import re
from collections import Counter

DEVANAGARI = re.compile(r"[ऀ-ॿ]")


def has_devanagari(text: str) -> bool:
    return bool(DEVANAGARI.search(text))


def lang_counts(tags: list[str]) -> dict[str, int]:
    c = Counter(tags)
    return {"Hin": c.get("Hin", 0), "Eng": c.get("Eng", 0), "O": c.get("O", 0)}


def code_mixing_index(tags: list[str]) -> float:
    """Code-Mixing Index (Das and Gambäck, 2014).

    CMI = 100 * (1 - max_lang_words / (all_words - other_words)).
    0 means a single language; 50 is the maximum for two languages (an even mix).
    Words tagged O (mentions, punctuation, emojis) are left out of both counts.
    """
    c = lang_counts(tags)
    lang_words = c["Hin"] + c["Eng"]
    if lang_words == 0:
        return 0.0
    return 100.0 * (1 - max(c["Hin"], c["Eng"]) / lang_words)


def writing_style(tokens: list[str], tags: list[str]) -> str:
    """One of: english, romanized_hindi, native_hindi, code_mixed_roman,
    code_mixed_native, other (no Hindi or English words at all)."""
    c = lang_counts(tags)
    native = any(has_devanagari(t) for t, g in zip(tokens, tags) if g == "Hin")
    if c["Hin"] == 0 and c["Eng"] == 0:
        return "other"
    if c["Hin"] == 0:
        return "english"
    if c["Eng"] == 0:
        return "native_hindi" if native else "romanized_hindi"
    return "code_mixed_native" if native else "code_mixed_roman"
