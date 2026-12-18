"""Token-level text cleaning for SentiMix tweets.

Cleaning works on (tokens, tags) pairs, not on raw strings, so every cleaned
token keeps its language tag. The token tagger (Part 5) and span
transliteration (Part 6) depend on that alignment.

What it fixes, based on the Part 1 EDA:
    @ vinod _ bansal              -> <user>       (mentions split into pieces)
    https // t . co / HmH8M7PTaK  -> <url>        (URLs split into pieces)
    # ModiSwearingIn              -> ModiSwearingIn (hashtag word kept)
    RT @ ...                      -> retweet marker removed
    …                             -> truncation marker removed
    bahuttt / !!!!!               -> bahutt / !!  (elongation capped at 2)
    😔😔😭                         -> 😔 😔 😭     (emojis become separate tokens)

    #कबीर_साहेब  / curly ’   -> कबीर_साहेब / '  (joined hashtags, straight quotes)
    Devanagari words tagged O -> tagged Hin (SentiMix tags all Devanagari as O)

It never removes emojis or punctuation, because they carry sentiment.

Each tweet gets two text views:
    text_clean        lowercased tokens with <user>/<url>, for TF-IDF and LSTMs
    text_transformer  same, but emojis written as words and placeholders as
                      @user / http, which pretrained tokenizers handle better
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from pathlib import Path

import emoji
import pandas as pd

from src.codemix import has_devanagari

URL_START = {"http", "https"}
URL_PARTS = {"//", ":", "/", ":/", "://", "t", ".", "co", "tco", "t.co", "/…", "…"}
ELLIPSIS = {"…"}
QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})
HANDLE_PIECE = re.compile(r"[A-Za-z0-9_]+")
ELONGATION = re.compile(r"(.)\1{2,}")
ACCENTED = re.compile(r"[À-ɏ]")      # Latin letters with accents (á, ě, ů ...)
INVISIBLE = dict.fromkeys(map(ord, "️︎​‌﻿"))

DEFAULTS = {
    "unicode_form": "NFC",
    "lowercase_roman": True,
    "max_char_repeat": 2,
    "user_token": "<user>",
    "url_token": "<url>",
    "hashtag_mode": "word",          # "word": keep the word, "keep": "#word" as one token
    "drop_rt": True,
    "drop_ellipsis": True,
    "split_emojis": True,
    "collapse_placeholders": True,   # "<user> <user> <user>" -> "<user>"
    "transformer_user": "@user",
    "transformer_url": "http",
    "noise_accent_chars": 2,
    "retag_devanagari": True,        # Devanagari tokens tagged O in SentiMix -> Hin
}

# Bump when cleaning changes, so stale clean files are rebuilt automatically.
CLEAN_VERSION = 2


def _opts(cfg: dict | None) -> dict:
    o = dict(DEFAULTS)
    if cfg:
        o.update({k: v for k, v in cfg.items() if k in DEFAULTS})
    return o


def _split_emoji_token(tok: str, tag: str) -> list[tuple[str, str]]:
    """'good😂' -> [('good', tag), ('😂', 'O')]; '😔😔' -> [('😔','O'), ('😔','O')]."""
    found = emoji.emoji_list(tok)
    if not found:
        return [(tok, tag)]
    out, pos = [], 0
    for e in found:
        if e["match_start"] > pos:
            out.append((tok[pos:e["match_start"]], tag))
        out.append((e["emoji"], "O"))
        pos = e["match_end"]
    if pos < len(tok):
        out.append((tok[pos:], tag))
    return out


def clean_tokens(tokens: list[str], tags: list[str], cfg: dict | None = None):
    """Clean one tweet. Returns (tokens, tags, stats) with tokens and tags aligned."""
    o = _opts(cfg)
    stats: Counter = Counter()
    user, url = o["user_token"], o["url_token"]
    placeholders = {user, url}

    toks = [unicodedata.normalize(o["unicode_form"], t).translate(INVISIBLE).translate(QUOTES) for t in tokens]
    pairs = [(t, g) for t, g in zip(toks, tags) if t.strip()]
    n = len(pairs)
    out: list[tuple[str, str]] = []
    i = 0
    while i < n:
        tok, tag = pairs[i]
        low = tok.lower()

        # Mentions: "@ name", "@ vinod _ bansal", or an already joined "@name"
        if tok == "@" or (tok.startswith("@") and HANDLE_PIECE.fullmatch(tok[1:] or "-")):
            j = i + 1
            if tok == "@" and j < n and HANDLE_PIECE.fullmatch(pairs[j][0]):
                j += 1
                while j + 1 < n and pairs[j][0] == "_" and HANDLE_PIECE.fullmatch(pairs[j + 1][0]):
                    j += 2
            out.append((user, "O"))
            stats["mentions"] += 1
            i = j
            continue

        # URLs: "https // t . co / X", "https // tco / X", "https // t co / X"
        if low in URL_START:
            j, last_slash = i + 1, False
            while j < n and pairs[j][0].lower() in URL_PARTS:
                last_slash = pairs[j][0] == "/"
                j += 1
            if last_slash and j < n:
                j += 1                                   # the short link id
            while j < n and pairs[j][0] in ELLIPSIS | {"/…"}:
                j += 1                                   # truncation right after a link
            out.append((url, "O"))
            stats["urls"] += 1
            i = j
            continue

        # Retweet marker
        if o["drop_rt"] and low == "rt" and (i == 0 or (i + 1 < n and pairs[i + 1][0].startswith("@"))):
            stats["rt_removed"] += 1
            i += 1
            continue

        # Truncation marker
        if o["drop_ellipsis"] and tok in ELLIPSIS:
            stats["ellipsis_removed"] += 1
            i += 1
            continue

        # Hashtags: "# NewIndia"
        if tok == "#" and i + 1 < n and HANDLE_PIECE.fullmatch(pairs[i + 1][0]):
            word, wtag = pairs[i + 1]
            out.append((word if o["hashtag_mode"] == "word" else "#" + word, wtag))
            stats["hashtags"] += 1
            i += 2
            continue

        # Hashtags already joined to their word: "#कबीर_साहेब"
        if tok.startswith("#") and len(tok) > 1 and o["hashtag_mode"] == "word":
            tok = tok.lstrip("#")
            stats["hashtags"] += 1

        out.extend(_split_emoji_token(tok, tag) if o["split_emojis"] else [(tok, tag)])
        i += 1

    cleaned: list[tuple[str, str]] = []
    for tok, tag in out:
        if tok not in placeholders:
            capped = ELONGATION.sub(lambda m: m.group(1) * o["max_char_repeat"], tok)
            if capped != tok:
                stats["elongations"] += 1
                tok = capped
            if o["lowercase_roman"]:
                tok = tok.lower()                        # no effect on Devanagari
        if emoji.is_emoji(tok):
            stats["emojis"] += 1
        if o["retag_devanagari"] and tag != "Hin" and has_devanagari(tok):
            tag = "Hin"
            stats["devanagari_retagged"] += 1
        cleaned.append((tok, tag))

    # Cap runs of the same emoji or placeholder ("😂 😂 😂 😂" -> "😂 😂")
    final: list[tuple[str, str]] = []
    for tok, tag in cleaned:
        is_ph = tok in placeholders
        limit = 1 if (is_ph and o["collapse_placeholders"]) else o["max_char_repeat"]
        run = 0
        for prev, _ in reversed(final):
            if prev != tok:
                break
            run += 1
        if (is_ph or emoji.is_emoji(tok)) and run >= limit:
            stats["repeats_capped"] += 1
            continue
        final.append((tok, tag))

    return [t for t, _ in final], [g for _, g in final], stats


def to_transformer_text(tokens: list[str], cfg: dict | None = None) -> str:
    """Text for pretrained models: emojis as words, placeholders as @user / http."""
    o = _opts(cfg)
    words = []
    for t in tokens:
        if t == o["user_token"]:
            words.append(o["transformer_user"])
        elif t == o["url_token"]:
            words.append(o["transformer_url"])
        elif emoji.is_emoji(t):
            words.append(emoji.demojize(t, delimiters=("", "")).replace("_", " "))
        else:
            words.append(t)
    return " ".join(words)


def is_noisy(text: str, min_accented: int = 2) -> bool:
    """Flag tweets that look like another language written with accents (e.g. Czech)."""
    return len(ACCENTED.findall(text)) >= min_accented


def clean_frame(df: pd.DataFrame, cfg: dict | None = None) -> tuple[pd.DataFrame, Counter]:
    """Add cleaned columns to a split. Original tokens, tags and text are kept."""
    o = _opts(cfg)
    total: Counter = Counter()
    rows = []
    for toks, tags in zip(df["tokens"], df["tags"]):
        ct, cg, st = clean_tokens(toks, tags, cfg)
        total.update(st)
        rows.append((ct, cg, " ".join(ct), to_transformer_text(ct, cfg)))
    out = df.copy()
    out["tokens_clean"], out["tags_clean"], out["text_clean"], out["text_transformer"] = zip(*rows)
    out["noisy"] = out["text"].map(lambda t: is_noisy(t, o["noise_accent_chars"]))
    out["has_devanagari"] = out["text"].map(has_devanagari)
    return out, total


def ensure_clean(cfg: dict, verbose: bool = True) -> dict:
    """Load the cleaned splits, building them from data/processed if missing.

    Every later notebook calls this, so it does not matter which notebook ran first.
    """
    from src.data_loading import SPLITS, ensure_processed

    clean_dir = Path(cfg["paths"]["clean_dir"])
    version_file = clean_dir / "clean_version.txt"
    current = version_file.exists() and version_file.read_text(encoding="utf-8").strip() == str(CLEAN_VERSION)
    if current and all((clean_dir / f"{s}.jsonl").exists() for s in SPLITS):
        return {s: pd.read_json(clean_dir / f"{s}.jsonl", lines=True, dtype={"id": str}) for s in SPLITS}

    pcfg = cfg.get("preprocessing", {})
    frames = ensure_processed(cfg, verbose=verbose)
    out = {}
    for split, df in frames.items():
        cdf, _ = clean_frame(df, pcfg)
        if split == "train" and pcfg.get("drop_noisy_from_train", False):
            if verbose:
                print(f"train: dropping {int(cdf['noisy'].sum())} noisy tweets (val/test untouched)")
            cdf = cdf[~cdf["noisy"]].reset_index(drop=True)
        out[split] = cdf
    save_clean(out, clean_dir)
    return out


def save_clean(frames: dict, clean_dir: Path) -> None:
    clean_dir = Path(clean_dir)
    clean_dir.mkdir(parents=True, exist_ok=True)
    for split, df in frames.items():
        df.to_json(clean_dir / f"{split}.jsonl", orient="records", lines=True, force_ascii=False)
    (clean_dir / "clean_version.txt").write_text(str(CLEAN_VERSION), encoding="utf-8")
    print("Saved clean splits:", ", ".join(f"{s} ({len(d)})" for s, d in frames.items()), "->", clean_dir)
