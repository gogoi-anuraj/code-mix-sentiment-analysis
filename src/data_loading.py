"""Download, parse and split the SentiMix Hinglish corpus (SemEval-2020 Task 9).

The release uses a CoNLL-style layout. Each tweet starts with a meta line,
followed by one token per line with its language tag, and a blank line between
tweets:

    meta    3       positive
    @       O
    nehantics       Hin
    Haan    Hin
    ...

The loader does not rely on exact file names. It reads every text file in the
release, keeps files whose tags contain Hindi (dropping the Spanglish task),
guesses the split from the file name, and prints what it chose so you can check.

Encoding repair: the official test file is mojibake (UTF-8 read as
Windows-1252), e.g. "…" appears as "â€¦" and 😅 as "ðŸ˜…". Every token in
every split goes through ftfy.fix_text, which repairs such text and leaves
correct text unchanged, so all three splits are encoded the same way.

Output: one JSONL file per split in data/processed with fields
id, split, tokens, tags (Hin/Eng/O), raw_tags, text, label.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import ftfy
import pandas as pd

# Bump when parsing changes, so stale processed files are rebuilt automatically.
LOADER_VERSION = 2

LABELS = {"negative", "neutral", "positive"}

# Map every tag spelling seen in the release onto three classes.
# Anything else (O, univ, NE, mixed, symbols) becomes O; raw tags are kept too.
TAG_MAP = {"hin": "Hin", "hi": "Hin", "eng": "Eng", "en": "Eng"}

SPLIT_KEYWORDS = [
    ("test", "test"),
    ("dev", "val"),
    ("valid", "val"),
    ("trial", "val"),
    ("train", "train"),
]


# ---------------------------------------------------------------- download ----

def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_sentimix(raw_dir: Path, url: str, md5: str | None = None) -> Path:
    """Download and unzip the release into raw_dir/sentimix. Skips work already done."""
    raw_dir = Path(raw_dir)
    zip_path = raw_dir / "Semeval_2020_task9_data.zip"
    out_dir = raw_dir / "sentimix"

    if not zip_path.exists():
        print("Downloading", url)
        urllib.request.urlretrieve(url, zip_path)
    if md5:
        got = md5sum(zip_path)
        if got != md5:
            raise ValueError(f"Checksum mismatch: expected {md5}, got {got}. Delete {zip_path} and retry.")
        print("Checksum OK")

    if not out_dir.exists():
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(out_dir)
        # Some releases nest more zips inside; unpack those too.
        for inner in list(out_dir.rglob("*.zip")):
            with zipfile.ZipFile(inner) as z:
                z.extractall(inner.with_suffix(""))
    return out_dir


# ----------------------------------------------------------------- parsing ----

MOJIBAKE_MARKERS = ("â€", "ðŸ", "Ã", "à¤", "à¥", "à¨", "à©")


def fix_encoding(token: str) -> str:
    """Repair mojibake ("ðŸ˜…" -> "😅"); correct text is returned unchanged.

    Only encoding is repaired: quotes, HTML entities and character widths are
    left for preprocessing, so the stored tokens stay close to the release.
    """
    return ftfy.fix_text(
        token, uncurl_quotes=False, unescape_html=False,
        fix_character_width=False, fix_latin_ligatures=False, normalization=None,
    )


def count_mojibake(texts) -> int:
    """How many texts still contain typical mojibake sequences."""
    return sum(any(m in t for m in MOJIBAKE_MARKERS) for t in texts)


def _split_line(line: str) -> list[str]:
    parts = line.split("\t")
    if len(parts) == 1:
        parts = line.split()
    return [p.strip() for p in parts]


def parse_conll(path: Path) -> list[dict]:
    """Parse one CoNLL-style file into a list of tweets."""
    tweets: list[dict] = []
    cur: dict | None = None

    def flush():
        if cur is not None and cur["tokens"]:
            tweets.append(cur)

    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if not line.strip():
                flush()
                cur = None
                continue
            parts = _split_line(line)
            if parts[0].lower() == "meta":
                flush()
                label = parts[2].lower() if len(parts) > 2 and parts[2] else None
                cur = {
                    "id": parts[1] if len(parts) > 1 else None,
                    "label": label if label in LABELS else None,
                    "tokens": [],
                    "raw_tags": [],
                }
            elif cur is not None and parts[0]:
                cur["tokens"].append(fix_encoding(parts[0]))
                cur["raw_tags"].append(parts[1] if len(parts) > 1 else "O")
    flush()

    for t in tweets:
        t["tags"] = [TAG_MAP.get(r.lower(), "O") for r in t["raw_tags"]]
        t["text"] = " ".join(t["tokens"])
    return tweets


def _is_conll(path: Path) -> bool:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.strip():
                    return line.strip().lower().startswith("meta")
    except (UnicodeDecodeError, IsADirectoryError):
        return False
    return False


def _guess_split(name: str) -> str | None:
    name = name.lower()
    for key, split in SPLIT_KEYWORDS:
        if key in name:
            return split
    return None


def _is_hinglish(tweets: list[dict]) -> bool:
    tags = Counter(r.lower() for t in tweets[:500] for r in t["raw_tags"])
    return (tags["hin"] + tags["hi"]) > 0 and (tags["spa"] + tags["lang2"]) == 0


def _read_label_file(path: Path) -> dict[str, str]:
    """Read a separate id -> label file (csv, tsv or space separated), if it is one."""
    pairs = {}
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = [p.strip().strip('"') for p in re.split(r"[,\t ]+", line.strip()) if p.strip()]
                if len(parts) >= 2 and parts[-1].lower() in LABELS:
                    pairs[parts[0]] = parts[-1].lower()
    except (UnicodeDecodeError, IsADirectoryError):
        return {}
    return pairs


def _preference(path: Path) -> tuple:
    """When several files map to one split, prefer the official re-split
    (names with 'split', '14k' or '3k'), then labelled/updated versions."""
    n = path.name.lower()
    return (
        any(k in n for k in ("split", "14k", "3k")),
        "label" in n and "unlabel" not in n.replace("unalbel", "unlabel"),
        "updated" in n,
    )


# ------------------------------------------------------------------ loading ----

def find_sentimix_files(root: Path, verbose: bool = True) -> dict:
    """Find the Hinglish CoNLL files per split and any separate label files."""
    candidates: dict[str, list[tuple[Path, list[dict]]]] = {"train": [], "val": [], "test": []}
    label_files: dict[Path, dict[str, str]] = {}
    skipped = []

    for path in sorted(Path(root).rglob("*")):
        if not path.is_file() or path.suffix.lower() in {".zip", ".pdf", ".py", ".md"}:
            continue
        if _is_conll(path):
            tweets = parse_conll(path)
            split = _guess_split(path.name)
            if not _is_hinglish(tweets):
                skipped.append((path.name, "not Hinglish"))
            elif split is None:
                skipped.append((path.name, "split unclear from name"))
            else:
                candidates[split].append((path, tweets))
        else:
            pairs = _read_label_file(path)
            if len(pairs) >= 100:
                label_files[path] = pairs

    chosen = {}
    for split, items in candidates.items():
        if items:
            items.sort(key=lambda it: _preference(it[0]), reverse=True)
            chosen[split] = items[0]
            for p, tw in items[1:]:
                skipped.append((p.name, f"another {split} file was preferred"))

    if verbose:
        print("Files found:")
        for split, (p, tw) in chosen.items():
            n_lab = sum(t["label"] is not None for t in tw)
            print(f"  {split:5s} <- {p.name}  ({len(tw)} tweets, {n_lab} with labels)")
        for p, pairs in label_files.items():
            print(f"  label file: {p.name} ({len(pairs)} labels)")
        for name, why in skipped:
            print(f"  skipped: {name} ({why})")
    return {"chosen": chosen, "label_files": label_files}


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _stratified_take(df: pd.DataFrame, n: int, seed: int) -> pd.Index:
    from sklearn.model_selection import train_test_split

    _, take = train_test_split(df.index, test_size=n, stratify=df["label"], random_state=seed)
    return pd.Index(take)


def load_sentimix(root: Path, seed: int = 42, fallback_size: int = 3000, verbose: bool = True):
    """Return ({split: DataFrame}, report) with leakage between splits removed."""
    found = find_sentimix_files(root, verbose=verbose)
    chosen, label_files = found["chosen"], found["label_files"]
    if "train" not in chosen:
        raise FileNotFoundError("No Hinglish training file found. Check the extracted folder.")

    frames = {}
    for split, (path, tweets) in chosen.items():
        df = pd.DataFrame(tweets)
        df["split"] = split
        df["id"] = df["id"].astype(str)
        frames[split] = df

    report = {"loader_version": LOADER_VERSION,
              "source_files": {s: p.name for s, (p, _) in chosen.items()}, "notes": []}

    # Join test labels from a separate file when the test file has none.
    if "test" in frames and frames["test"]["label"].isna().all():
        for path, pairs in label_files.items():
            hit = frames["test"]["id"].map(pairs)
            if hit.notna().mean() > 0.9:
                frames["test"]["label"] = hit
                report["notes"].append(f"test labels joined from {path.name}")
                break

    # Unlabelled rows cannot be used for training or scoring.
    for split, df in frames.items():
        missing = df["label"].isna().sum()
        if missing:
            report["notes"].append(f"{split}: dropped {missing} tweets without a label")
            frames[split] = df[df["label"].notna()].reset_index(drop=True)

    # Fallbacks, carved out of train with a fixed seed and stratified by label.
    for split in ("test", "val"):
        if split not in frames or frames[split].empty:
            idx = _stratified_take(frames["train"], fallback_size, seed)
            frames[split] = frames["train"].loc[idx].assign(split=split).reset_index(drop=True)
            frames["train"] = frames["train"].drop(idx).reset_index(drop=True)
            report["notes"].append(f"{split}: no labelled file, carved {len(idx)} tweets from train")

    # Leakage: remove from train any tweet whose id or normalised text is in val or test.
    held_ids = set(frames["val"]["id"]) | set(frames["test"]["id"])
    held_txt = set(frames["val"]["text"].map(_norm_text)) | set(frames["test"]["text"].map(_norm_text))
    tr = frames["train"]
    leak = tr["id"].isin(held_ids) | tr["text"].map(_norm_text).isin(held_txt)
    report["train_removed_overlap_with_val_test"] = int(leak.sum())
    frames["train"] = tr[~leak].reset_index(drop=True)

    # Duplicates inside each split: keep the first copy; count label conflicts.
    report["duplicates_removed"] = {}
    report["duplicate_label_conflicts"] = {}
    for split, df in frames.items():
        key = df["text"].map(_norm_text)
        conflicts = df.assign(k=key).groupby("k")["label"].nunique().gt(1).sum()
        dup = key.duplicated()
        report["duplicates_removed"][split] = int(dup.sum())
        report["duplicate_label_conflicts"][split] = int(conflicts)
        frames[split] = df[~dup].reset_index(drop=True)

    report["mojibake_left"] = {s: count_mojibake(df["text"]) for s, df in frames.items()}
    report["sizes"] = {s: len(df) for s, df in frames.items()}
    report["label_counts"] = {s: df["label"].value_counts().to_dict() for s, df in frames.items()}
    report["raw_tag_counts"] = dict(Counter(r for df in frames.values() for tags in df["raw_tags"] for r in tags))
    return frames, report


def save_splits(frames: dict, out_dir: Path, report: dict | None = None) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["id", "split", "tokens", "tags", "raw_tags", "text", "label"]
    for split, df in frames.items():
        df[cols].to_json(out_dir / f"{split}.jsonl", orient="records", lines=True, force_ascii=False)
    if report is not None:
        (out_dir / "data_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved:", ", ".join(f"{s}.jsonl ({len(df)})" for s, df in frames.items()))


SPLITS = ("train", "val", "test")


def load_processed(processed_dir: Path) -> dict:
    """Read the saved splits back (used by every later part)."""
    return {
        s: pd.read_json(Path(processed_dir) / f"{s}.jsonl", lines=True, dtype={"id": str})
        for s in SPLITS
    }


def ensure_processed(cfg: dict, verbose: bool = True) -> dict:
    """Return the processed splits, downloading and building them if missing.

    Each Kaggle notebook has its own /kaggle/working, so later notebooks rebuild
    the data (a 3 MB download, under a minute) instead of depending on Part 1's output.
    The result is identical every time: fixed files, fixed checksum, fixed seed.
    """
    processed = Path(cfg["paths"]["processed_dir"])
    report_path = processed / "data_report.json"
    current = report_path.exists() and json.loads(report_path.read_text(encoding="utf-8")).get("loader_version") == LOADER_VERSION
    if not current or not all((processed / f"{s}.jsonl").exists() for s in SPLITS):
        release = download_sentimix(cfg["paths"]["raw_dir"], cfg["data"]["sentimix_url"], cfg["data"]["sentimix_md5"])
        frames, report = load_sentimix(
            release, seed=cfg["project"]["seed"],
            fallback_size=cfg["data"]["fallback_split_size"], verbose=verbose,
        )
        save_splits(frames, processed, report)
    return load_processed(processed)
