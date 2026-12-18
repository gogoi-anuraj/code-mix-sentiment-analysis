"""Experiment 4: realistic noise added to test tweets.

Each perturbation edits the *original* tokens (before cleaning), then the tweet
goes through the normal cleaning, exactly as a new user's message would in the app.
So any damage the cleaning repairs (for example long letter runs) does not count
against the model, and damage it cannot repair does.

    elongation    bahut -> bahuuuuut        (cleaning caps runs at 2: bahuut)
    no_punct      drop . , ! ? and similar
    no_emoji      remove every emoji
    vowel_drop    bahut -> bht, pyaar -> pyr (Romanized Hindi words only)
    typos         one random letter edit (swap, drop, replace or insert)

All edits are seeded, so every model sees exactly the same noisy tweets.
"""

from __future__ import annotations

import random
import re
import string

import emoji
import pandas as pd

PERTURBATIONS = ["elongation", "no_punct", "no_emoji", "vowel_drop", "typos"]
DESCRIPTIONS = {
    "elongation": "letters repeated (bahut → bahuuuut)",
    "no_punct": "punctuation removed",
    "no_emoji": "emojis removed",
    "vowel_drop": "vowels dropped (bahut → bht)",
    "typos": "random typos",
}
PUNCT = set(".,!?;:'\"…()[]{}-–—|*~`।॥")
LATIN_WORD = re.compile(r"^[A-Za-z]+$")
VOWELS = set("aeiouAEIOU")


def _latin(tok: str, min_len: int) -> bool:
    return bool(LATIN_WORD.match(tok)) and len(tok) >= min_len


def elongate(tok: str, rng: random.Random) -> str:
    """Repeat the last vowel (or the last letter) 3 to 5 extra times."""
    idx = max((i for i, c in enumerate(tok) if c in VOWELS), default=len(tok) - 1)
    return tok[: idx + 1] + tok[idx] * rng.randint(3, 5) + tok[idx + 1:]


def drop_vowels(tok: str) -> str:
    """Keep the first letter, drop later vowels: bahut -> bht, accha -> acch."""
    return tok[0] + "".join(c for c in tok[1:] if c not in VOWELS)


def typo(tok: str, rng: random.Random) -> str:
    """One edit away from the word, never touching the first letter (always a real change)."""
    for _ in range(10):
        out = _one_edit(tok, rng)
        if out != tok:
            return out
    return tok


def _one_edit(tok: str, rng: random.Random) -> str:
    i = rng.randint(1, len(tok) - 1)
    op = rng.choice(["swap", "drop", "replace", "insert"])
    if op == "swap" and i < len(tok) - 1:
        return tok[:i] + tok[i + 1] + tok[i] + tok[i + 2:]
    if op == "drop":
        return tok[:i] + tok[i + 1:]
    letter = rng.choice(string.ascii_lowercase)
    if op == "insert":
        return tok[:i] + letter + tok[i:]
    return tok[:i] + letter + tok[i + 1:]


def protected_positions(tokens: list[str]) -> set[int]:
    """Token positions inside links ("https // t . co / X") and mentions ("@ name"), never edited.

    SentiMix splits links and mentions into pieces; dropping the "." of a link or
    misspelling a handle would break the cleaning step's <url>/<user> detection,
    which is not the kind of noise this experiment is about.
    """
    from src.preprocessing import URL_PARTS, URL_START

    keep, i, n = set(), 0, len(tokens)
    while i < n:
        if tokens[i].lower() in URL_START:
            j = i + 1
            while j < n and tokens[j].lower() in URL_PARTS:
                j += 1
            j = min(n, j + 1)                                     # the short link id
            keep.update(range(i, j))
            i = j
        elif tokens[i].startswith("@"):
            keep.update(range(i, min(n, i + 2)))
            i += 2
        else:
            i += 1
    return keep


def perturb_tokens(tokens: list[str], tags: list[str], kind: str, rng: random.Random,
                   rate: float = 1.0) -> tuple[list[str], list[str]]:
    """One tweet's (tokens, tags) with the perturbation applied; tags stay aligned."""
    keep = protected_positions(tokens)
    out_t, out_g = [], []
    for pos, (tok, tag) in enumerate(zip(tokens, tags)):
        if pos in keep:
            out_t.append(tok)
            out_g.append(tag)
            continue
        if kind == "no_punct" and tok and all(c in PUNCT for c in tok):
            continue
        if kind == "no_emoji":
            tok = emoji.replace_emoji(tok, "").strip()
            if not tok:
                continue
        elif kind == "elongation" and _latin(tok, 3) and rng.random() < rate:
            tok = elongate(tok, rng)
        elif kind == "vowel_drop" and tag == "Hin" and _latin(tok, 4) and rng.random() < rate:
            short = drop_vowels(tok)
            tok = short if len(short) >= 2 else tok
        elif kind == "typos" and _latin(tok, 3) and rng.random() < rate:
            tok = typo(tok, rng)
        out_t.append(tok)
        out_g.append(tag)
    return out_t, out_g


def perturb_frame(df: pd.DataFrame, kind: str, rate: float, seed: int, cfg: dict) -> pd.DataFrame:
    """Perturbed copy of a split (from its original tokens), cleaned again, with a 'changed' flag."""
    from src.preprocessing import clean_frame

    if kind not in PERTURBATIONS:
        raise ValueError(f"unknown perturbation {kind}; choose from {PERTURBATIONS}")
    rng = random.Random(seed)
    pairs = [perturb_tokens(list(t), list(g), kind, rng, rate) for t, g in zip(df["tokens"], df["tags"])]
    noisy = df[["id", "label", "tokens", "tags"]].copy()
    noisy["tokens"], noisy["tags"] = [p[0] for p in pairs], [p[1] for p in pairs]
    noisy["text"] = [" ".join(t) for t in noisy["tokens"]]
    cleaned, _ = clean_frame(noisy, cfg.get("preprocessing", {}))
    cleaned["changed"] = [a != b for a, b in zip(cleaned["text_clean"], df["text_clean"])]
    return cleaned.reset_index(drop=True)
