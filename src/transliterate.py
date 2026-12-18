"""Roman-to-Devanagari transliteration, word level and span level.

Three layers:

1. CT2Transliterator (word level)
   AI4Bharat's IndicXlit model, converted to CTranslate2 so it runs on modern
   Python (the official package needs fairseq, which breaks on Python 3.11+).
   Gives the top-k Devanagari candidates for a Roman word, with model scores.

2. Frequency re-ranking (Part 0 finding: the right answer was usually in the
   top 3 but not first, e.g. kal -> काल before कल). Each candidate gets
       final score = model score + lam * zipf(candidate)
   where zipf is the word's frequency in real Hindi text (wordfreq, log10 scale,
   0 for words never seen). Common real words beat rare or invented ones, which
   also pushes down acronym-style outputs like आईडीआईएल for "dil". lam is tuned
   on held-out Aksharantar pairs, not guessed.

3. SpanTransliterator (sentence level)
   Converts only the words the tagger marks Hin, and only Latin-script words
   that look like real words. Everything else is kept: English words, names
   the tagger calls Eng, placeholders, emojis, punctuation, numbers, and
   all-consonant tokens like "bjp" or "bc" (acronyms and slang abbreviations).
   Every unique word is transliterated once and cached.

   Short-word safety rule (Part 6 finding): for very short words the model
   often spells the letters out ("ki" -> ईकेआई, "to" -> ईटीओ). With 10
   candidates the right word is usually present (की at #8, तो at #8) and
   re-ranking picks it. If, for a word of 3 letters or fewer, even the best
   re-ranked candidate is not a known Hindi word, the Roman word is kept.
"""

from __future__ import annotations

import json
import os
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

_LATIN_WORD = re.compile(r"^[a-z]+$")
_VOWEL = re.compile(r"[aeiouy]")


# --------------------------------------------------------------- word level ----

class CT2Transliterator:
    """Word-level transliteration with IndicXlit weights served by CTranslate2."""

    def __init__(self, repo_id: str, subdir: str, lang: str = "hi", beam_size: int = 5, device: str = "cpu"):
        import ctranslate2
        from huggingface_hub import snapshot_download

        local = os.path.join(snapshot_download(repo_id=repo_id, allow_patterns=f"{subdir}/*"), subdir)
        self.prefix = f"__{lang}__"
        self.beam_size = beam_size
        self._cache: dict[tuple[str, int], tuple[list[str], list[float]]] = {}
        self.model, self.device = None, "cpu"

        if device in ("auto", "cuda"):
            # A GPU can be visible while the CUDA libraries CTranslate2 needs are missing
            # (e.g. "libcublas.so.12 is not found"). That only shows up on the first
            # translation, so run a tiny one now and fall back to CPU if it fails.
            try:
                if ctranslate2.get_cuda_device_count() == 0:
                    raise RuntimeError("no CUDA device")
                model = ctranslate2.Translator(local, device="cuda")
                model.translate_batch([[self.prefix, "a"]], beam_size=1)
                self.model, self.device = model, "cuda"
            except Exception as e:                      # noqa: BLE001
                if device == "cuda":
                    raise
                print(f"Transliterator: GPU not usable ({str(e).splitlines()[0]}); using CPU.")
        if self.model is None:
            self.model = ctranslate2.Translator(local, device="cpu")

    def translit_scored(self, words: list[str], topk: int = 1, batch_size: int = 256):
        """For each word: (candidates, model scores), best first. Non-words come back unchanged."""
        topk = max(1, topk)
        out: list = [None] * len(words)
        todo_idx, todo_words = [], []
        for i, word in enumerate(words):
            w = word.lower()
            if not _LATIN_WORD.match(w):
                out[i] = ([word], [0.0])
            elif (w, topk) in self._cache:
                out[i] = self._cache[(w, topk)]
            else:
                todo_idx.append(i)
                todo_words.append(w)
        for start in range(0, len(todo_words), batch_size):
            chunk = todo_words[start:start + batch_size]
            results = self.model.translate_batch(
                [[self.prefix] + list(w) for w in chunk],
                beam_size=max(self.beam_size, topk), num_hypotheses=topk, return_scores=True,
            )
            for j, (w, res) in enumerate(zip(chunk, results)):
                cands = ["".join(h) for h in res.hypotheses]
                scores = [float(s) for s in res.scores]
                self._cache[(w, topk)] = (cands, scores)
                out[todo_idx[start + j]] = (cands, scores)
        return out

    def translit_words(self, words: list[str], topk: int = 1) -> list[list[str]]:
        """Candidates only (kept for Part 0's notebook)."""
        return [c for c, _ in self.translit_scored(words, topk)]

    def translit_word(self, word: str, topk: int = 1) -> list[str]:
        return self.translit_words([word], topk=topk)[0]


def load_transliterator(cfg: dict):
    """Build the engine named in config.yaml -> transliteration.backend."""
    t = cfg["transliteration"]
    if t["backend"] == "ct2":
        return CT2Transliterator(repo_id=t["ct2_repo"], subdir=t["ct2_subdir"], lang=t["lang"],
                                 beam_size=t["beam_size"], device=t.get("device", "cpu"))
    raise NotImplementedError(f"Backend '{t['backend']}' is not implemented.")


# --------------------------------------------------------------- re-ranking ----

class HindiFrequency:
    """Zipf frequency of Devanagari words (log10 per billion words; 0 = unseen)."""

    def __init__(self, lang: str = "hi"):
        from wordfreq import zipf_frequency

        self._zipf, self.lang, self._cache = zipf_frequency, lang, {}

    def __call__(self, word: str) -> float:
        if word not in self._cache:
            self._cache[word] = float(self._zipf(word, self.lang))
        return self._cache[word]


def rerank(candidates: list[str], scores: list[float], freq, lam: float) -> list[str]:
    """Order candidates by model score + lam * frequency (lam = 0 keeps the model's order)."""
    if lam == 0 or len(candidates) < 2:
        return list(candidates)
    final = [s + lam * freq(c) for c, s in zip(candidates, scores)]
    order = sorted(range(len(candidates)), key=lambda i: -final[i])
    return [candidates[i] for i in order]


# ---------------------------------------------------------------- span level ----

def should_transliterate(token: str, tag: str, min_len: int = 2, skip_no_vowel: bool = True) -> bool:
    """Only Hin-tagged, Latin-script, word-like tokens are converted."""
    if tag != "Hin" or not _LATIN_WORD.match(token) or len(token) < min_len:
        return False
    if skip_no_vowel and not _VOWEL.search(token):
        return False                       # bjp, bc, pm, bht: acronyms and abbreviations stay
    return True


class SpanTransliterator:
    def __init__(self, engine, freq=None, lam: float = 1.0, topk: int = 10, min_len: int = 2,
                 skip_no_vowel: bool = True, short_len: int = 3, short_needs_known: bool = True):
        self.engine, self.freq, self.lam, self.topk = engine, freq, lam, topk
        self.min_len, self.skip_no_vowel = min_len, skip_no_vowel
        self.short_len, self.short_needs_known = short_len, short_needs_known
        self._best: dict[str, str] = {}
        self.kept_short: set[str] = set()

    def best(self, words: list[str]) -> list[str]:
        """Best Devanagari form for each word (cached). May return the Roman word unchanged."""
        todo = sorted({w for w in words if w not in self._best})
        if todo:
            for w, (cands, scores) in zip(todo, self.engine.translit_scored(todo, self.topk)):
                ranked = rerank(cands, scores, self.freq, self.lam) if self.freq else cands
                choice = ranked[0]
                if (self.freq and self.short_needs_known and len(w) <= self.short_len
                        and self.freq(choice) == 0):
                    choice = w                    # no real Hindi word found: keep the Roman spelling
                    self.kept_short.add(w)
                self._best[w] = choice
        return [self._best[w] for w in words]

    def prepare(self, token_lists, tag_lists) -> int:
        """Transliterate every convertible word in a corpus at once (fast, batched)."""
        words = {t for toks, tags in zip(token_lists, tag_lists) for t, g in zip(toks, tags)
                 if should_transliterate(t, g, self.min_len, self.skip_no_vowel)}
        self.best(sorted(words))
        return len(words)

    def normalize(self, tokens: list[str], tags: list[str]) -> list[str]:
        """Same tokens, with the convertible Hindi words replaced by Devanagari."""
        idx = [i for i, (t, g) in enumerate(zip(tokens, tags))
               if should_transliterate(t, g, self.min_len, self.skip_no_vowel)]
        out = list(tokens)
        for i, dev in zip(idx, self.best([tokens[i] for i in idx])):
            out[i] = dev
        return out


# ----------------------------------------------------- evaluation word pairs ----

def load_aksharantar_pairs(zip_path: Path, split: str, max_words: int | None = None,
                           seed: int = 42) -> dict[str, set[str]]:
    """Roman word -> set of accepted Devanagari spellings, from the Aksharantar Hindi zip.

    The loader looks inside the zip for a file whose name contains the split
    ("valid" or "test") and reads JSON lines or a JSON list, so it does not
    depend on exact file names.
    """
    pairs: dict[str, set[str]] = defaultdict(set)
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if split in n.lower() and n.lower().endswith((".json", ".jsonl"))]
        if not names:
            raise FileNotFoundError(f"No '{split}' file in {zip_path}: {z.namelist()[:10]}")
        raw = z.read(sorted(names)[0]).decode("utf-8")
    try:
        rows = json.loads(raw)
        rows = rows if isinstance(rows, list) else [rows]
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    for r in rows:
        roman, native = str(r.get("english word", "")).strip().lower(), str(r.get("native word", "")).strip()
        if _LATIN_WORD.match(roman) and native:
            pairs[roman].add(native)
    keys = sorted(pairs)
    if max_words and len(keys) > max_words:
        keys = list(np.random.default_rng(seed).choice(keys, size=max_words, replace=False))
    return {k: pairs[k] for k in keys}


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score_transliteration(pairs: dict[str, set[str]], ranked: dict[str, list[str]], k: int = 5) -> dict:
    """Top-1 and top-k accuracy, and character error rate of the top-1 against the closest reference."""
    top1 = topk = 0
    edits = chars = 0
    for roman, refs in pairs.items():
        cands = ranked[roman]
        top1 += cands[0] in refs
        topk += any(c in refs for c in cands[:k])
        best_ref = min(refs, key=lambda r: edit_distance(cands[0], r))
        edits += edit_distance(cands[0], best_ref)
        chars += len(best_ref)
    n = len(pairs)
    return {"words": n, "top1": top1 / n, f"top{k}": topk / n, "cer": edits / max(1, chars)}


# ---------------------------------------------------------- corpus building ----

def normalize_frames(frames: dict, span: SpanTransliterator, tag_sources: dict) -> dict:
    """Add normalized token columns, one per tag source.

    tag_sources maps a suffix to a list of tag lists per split, e.g.
        {"pred": {"train": [...], ...}, "gold": {"train": df["tags_clean"], ...}}
    giving tokens_norm_pred / tokens_norm_gold and their text views.
    """
    from src.preprocessing import to_transformer_text

    out = {}
    for split, df in frames.items():
        df = df.copy()
        for name, tags_by_split in tag_sources.items():
            tags = list(tags_by_split[split])
            span.prepare(df["tokens_clean"], tags)
            toks = [span.normalize(list(t), list(g)) for t, g in zip(df["tokens_clean"], tags)]
            df[f"tags_{name}"] = [list(g) for g in tags]
            df[f"tokens_norm_{name}"] = toks
            df[f"text_norm_{name}"] = [" ".join(t) for t in toks]
            df[f"text_transformer_norm_{name}"] = [to_transformer_text(t) for t in toks]
        out[split] = df
    return out


def ensure_normalized(cfg: dict, verbose: bool = True) -> dict:
    """Load data/processed/norm/*.jsonl, or build them: tagger tags + gold tags, both normalized."""
    import pandas as pd

    from src.preprocessing import ensure_clean
    from src.tagger import ensure_tagger

    folder = Path(cfg["paths"]["norm_dir"])
    splits = ("train", "val", "test")
    if all((folder / f"{s}.jsonl").exists() for s in splits):
        return {s: pd.read_json(folder / f"{s}.jsonl", lines=True, dtype={"id": str}) for s in splits}

    t = cfg["transliteration"]
    data = ensure_clean(cfg, verbose=verbose)
    tagger = ensure_tagger(cfg, data=data, verbose=verbose)
    pred_tags = {s: tagger.tag_batch(list(df["tokens_clean"])) for s, df in data.items()}
    span = SpanTransliterator(load_transliterator(cfg), HindiFrequency(t["lang"]) if t["rescore"] else None,
                              lam=t["rescore_lambda"], topk=t["topk"], min_len=t["min_word_len"],
                              skip_no_vowel=t["skip_no_vowel"], short_len=t["short_word_len"],
                              short_needs_known=t["short_needs_known"])
    if verbose:
        print("Transliterating Hindi words (tagger tags and gold tags)...")
    frames = normalize_frames(data, span, {"pred": pred_tags, "gold": {s: df["tags_clean"] for s, df in data.items()}})
    folder.mkdir(parents=True, exist_ok=True)
    for s, df in frames.items():
        df.to_json(folder / f"{s}.jsonl", orient="records", lines=True, force_ascii=False)
    (folder / "norm_meta.json").write_text(json.dumps({k: t[k] for k in t}, ensure_ascii=False, indent=2), encoding="utf-8")
    if verbose:
        print("Saved normalized splits to", folder)
    return frames
