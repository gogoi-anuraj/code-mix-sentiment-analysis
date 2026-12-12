"""Roman-to-Devanagari transliteration engine.

Part 0 only needs the word-level engine, to confirm transliteration runs on
Kaggle. Part 6 adds span-level logic on top of it: transliterate only the
words the token tagger marks as Hindi, keep English words and symbols.

The default engine is AI4Bharat's IndicXlit model converted to CTranslate2
(Hugging Face repo set in config.yaml). The official ai4bharat-transliteration
package depends on fairseq, which does not run on Python 3.11+.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache

# Only plain Latin letters are sent to the model; anything else (numbers,
# emojis, @user, punctuation) is returned unchanged.
_LATIN_WORD = re.compile(r"^[a-z]+$")


class CT2Transliterator:
    """Word-level transliteration with IndicXlit weights served by CTranslate2."""

    def __init__(
        self,
        repo_id: str,
        subdir: str,
        lang: str = "hi",
        beam_size: int = 4,
        device: str = "cpu",
    ):
        import ctranslate2
        from huggingface_hub import snapshot_download

        local = snapshot_download(repo_id=repo_id, allow_patterns=f"{subdir}/*")
        self.model = ctranslate2.Translator(os.path.join(local, subdir), device=device)
        self.prefix = f"__{lang}__"
        self.beam_size = beam_size
        self._cache: dict[tuple[str, int], list[str]] = {}

    def translit_words(self, words: list[str], topk: int = 1) -> list[list[str]]:
        """Return up to `topk` Devanagari candidates per word, best first."""
        topk = max(1, topk)
        out: list[list[str] | None] = [None] * len(words)
        todo_idx, todo_words = [], []

        for i, word in enumerate(words):
            w = word.lower()
            if not _LATIN_WORD.match(w):
                out[i] = [word]                      # leave non-words untouched
            elif (w, topk) in self._cache:
                out[i] = self._cache[(w, topk)]
            else:
                todo_idx.append(i)
                todo_words.append(w)

        if todo_words:
            batch = [[self.prefix] + list(w) for w in todo_words]
            results = self.model.translate_batch(
                batch,
                beam_size=max(self.beam_size, topk),
                num_hypotheses=topk,
            )
            for i, w, res in zip(todo_idx, todo_words, results):
                candidates = ["".join(h) for h in res.hypotheses]
                self._cache[(w, topk)] = candidates
                out[i] = candidates

        return out  # type: ignore[return-value]

    def translit_word(self, word: str, topk: int = 1) -> list[str]:
        return self.translit_words([word], topk=topk)[0]


def load_transliterator(cfg: dict):
    """Build the engine named in config.yaml -> transliteration.backend."""
    t = cfg["transliteration"]
    if t["backend"] == "ct2":
        return CT2Transliterator(
            repo_id=t["ct2_repo"],
            subdir=t["ct2_subdir"],
            lang=t["lang"],
            beam_size=t["beam_size"],
        )
    raise NotImplementedError(
        f"Backend '{t['backend']}' is added only if the ct2 check fails (see Part 0)."
    )
