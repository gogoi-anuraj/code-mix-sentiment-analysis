"""Shared evaluation: metrics, the results log, saved predictions and figures.

Every model in the project (TF-IDF, LSTMs, MuRIL) reports through this module,
so all numbers in the README come from one place, computed the same way.

Rules this module enforces:
- Macro-F1 is the primary metric (every class counts equally).
- Every evaluated run is appended to results/results_log.csv with its settings.
- Predictions (with class probabilities when the model has them) are saved per
  split, so error analysis and Approach C (probability fusion) can reuse them
  without retraining.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

LOG_COLUMNS = [
    "run_id", "timestamp", "part", "model", "input", "approach", "seed", "split", "n",
    "accuracy", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high", "macro_f1_novel", "n_novel",
    "weighted_f1", "f1_negative", "f1_neutral", "f1_positive",
    "precision_macro", "recall_macro", "params", "notes",
]


def compute_metrics(y_true, y_pred, labels: list[str]) -> dict:
    """Accuracy, macro and weighted F1, and per-class precision/recall/F1."""
    y_true, y_pred = list(y_true), list(y_pred)
    p, r, f, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    m = {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": float(np.mean(f)),
        "weighted_f1": float(np.average(f, weights=support)) if support.sum() else 0.0,
        "precision_macro": float(np.mean(p)),
        "recall_macro": float(np.mean(r)),
    }
    for i, lab in enumerate(labels):
        m[f"precision_{lab}"] = float(p[i])
        m[f"recall_{lab}"] = float(r[i])
        m[f"f1_{lab}"] = float(f[i])
    return m


def bootstrap_ci(y_true, y_pred, labels: list[str], n_samples: int = 1000, seed: int = 42,
                 level: float = 0.95) -> tuple[float, float]:
    """95% confidence interval for Macro-F1 by resampling tweets with replacement.

    If two models' intervals overlap heavily, the gap between them may be noise.
    """
    from sklearn.metrics import f1_score

    yt, yp = np.asarray(list(y_true)), np.asarray(list(y_pred))
    rng = np.random.default_rng(seed)
    scores = np.empty(n_samples)
    for i in range(n_samples):
        idx = rng.integers(0, len(yt), len(yt))
        scores[i] = f1_score(yt[idx], yp[idx], labels=labels, average="macro", zero_division=0)
    alpha = (1 - level) / 2
    return float(np.quantile(scores, alpha)), float(np.quantile(scores, 1 - alpha))


def similarity_to_train(train_texts, texts, chunk: int = 500) -> np.ndarray:
    """Cosine similarity of each text to its closest training text (char 3-5 gram TF-IDF)."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    T_tr = vec.fit_transform(list(train_texts))
    T = vec.transform(list(texts))
    return np.concatenate([
        (T[i:i + chunk] @ T_tr.T).max(axis=1).toarray().ravel() for i in range(0, T.shape[0], chunk)
    ])


def evaluate_split(y_true, y_pred, labels: list[str], novel_mask=None, n_boot: int = 1000,
                   seed: int = 42) -> dict:
    """compute_metrics plus a bootstrap interval and the score on novel tweets only."""
    m = compute_metrics(y_true, y_pred, labels)
    if n_boot:
        m["macro_f1_ci_low"], m["macro_f1_ci_high"] = bootstrap_ci(y_true, y_pred, labels, n_boot, seed)
    if novel_mask is not None:
        mask = np.asarray(novel_mask, dtype=bool)
        yt, yp = np.asarray(list(y_true))[mask], np.asarray(list(y_pred))[mask]
        m["macro_f1_novel"] = compute_metrics(yt, yp, labels)["macro_f1"]
        m["n_novel"] = int(mask.sum())
    return m


def metrics_table(results: dict[str, dict], labels: list[str]) -> pd.DataFrame:
    """Readable table: one row per model, main metrics as percentages."""
    cols = ["accuracy", "macro_f1", "weighted_f1"] + [f"f1_{l}" for l in labels]
    df = pd.DataFrame({name: {c: m[c] for c in cols} for name, m in results.items()}).T
    return (df * 100).round(2)


def make_run_id(model: str, approach: str = "A", seed: int | None = None) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{model}_{approach}" + (f"_s{seed}" if seed is not None else "") + f"_{stamp}"


def log_result(cfg: dict, *, run_id: str, part: str, model: str, split: str, metrics: dict,
               input_view: str = "text_clean", approach: str = "A", seed: int | None = None,
               params: dict | None = None, notes: str = "") -> pd.DataFrame:
    """Append one evaluated run to the results log (created if missing)."""
    path = Path(cfg["paths"]["results_log"])
    row = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "part": part, "model": model, "input": input_view, "approach": approach,
        "seed": seed, "split": split,
        "params": json.dumps(params or {}, sort_keys=True, default=str),
        "notes": notes,
    }
    row.update({k: metrics.get(k) for k in LOG_COLUMNS if k in metrics})
    new = pd.DataFrame([row], columns=LOG_COLUMNS)
    if path.exists():
        old = pd.read_csv(path).reindex(columns=LOG_COLUMNS)    # older logs gain the new columns
        log = pd.concat([old, new.dropna(axis=1, how="all")], ignore_index=True).reindex(columns=LOG_COLUMNS)
    else:
        log = new
    log.to_csv(path, index=False)
    return log


def save_predictions(cfg: dict, run_id: str, split: str, df: pd.DataFrame, y_pred,
                     labels: list[str], proba: np.ndarray | None = None,
                     scores: np.ndarray | None = None) -> Path:
    """Save id, gold label, prediction and per-class probabilities (or raw scores)."""
    out = pd.DataFrame({"id": df["id"].values, "label": df["label"].values, "pred": list(y_pred)})
    if proba is not None:
        for i, lab in enumerate(labels):
            out[f"prob_{lab}"] = proba[:, i]
    if scores is not None:
        for i, lab in enumerate(labels):
            out[f"score_{lab}"] = scores[:, i]
    folder = Path(cfg["paths"]["predictions_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{run_id}_{split}.csv"
    out.to_csv(path, index=False)
    return path


def load_predictions(cfg: dict, model_prefix: str, split: str, approach: str = "A") -> pd.DataFrame | None:
    """Latest saved predictions for one model and approach, e.g. ('tfidf_svm', 'val', 'A').

    Run ids look like '<model>_<approach>_s<seed>_<time>', so matching '<model>_<approach>_'
    keeps 'bilstm_attn' from also matching 'bilstm_attn_tuned'.
    """
    files = find_predictions(cfg, model_prefix, split, approach)
    return pd.read_csv(files[-1], dtype={"id": str}) if files else None


def append_row(path: Path, row: dict) -> pd.DataFrame:
    """Append one row to a CSV log (created if missing). Empty fields are left blank."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row]).dropna(axis=1, how="all")
    log = pd.concat([pd.read_csv(path), new], ignore_index=True) if path.exists() else new
    log.to_csv(path, index=False)
    return log


def align_to(pred_df: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
    """Row positions in df for each saved prediction. Raises if any id is missing.

    pandas' get_indexer returns -1 for a missing id, and numpy treats -1 as
    "the last element", so a mismatch would silently select the wrong rows.
    """
    idx = pd.Index(df["id"].astype(str)).get_indexer(pred_df["id"].astype(str))
    missing = int((idx == -1).sum())
    if missing:
        raise ValueError(f"{missing} prediction ids are not in this split: predictions and data do not match")
    return idx


def time_inference(predict_fn, texts, repeats: int = 3) -> float:
    """Median milliseconds per text for predict_fn(texts), on the current device."""
    runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict_fn(texts)
        runs.append((time.perf_counter() - t0) * 1000 / len(texts))
    return float(np.median(runs))


def plot_confusion(ax, y_true, y_pred, labels: list[str], title: str = "") -> None:
    """Confusion matrix as counts, shaded by row share (recall), one sequential hue."""
    import matplotlib.pyplot as plt
    from src import plotting as P

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    share = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            color = "white" if share[i, j] > 0.6 else P.INK
            ax.text(j, i, f"{cm[i, j]:,}\n{share[i, j] * 100:.0f}%", ha="center", va="center",
                    fontsize=8.5, color=color)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    if title:
        ax.set_title(title, fontsize=11)
    plt.setp(ax.get_xticklabels(), rotation=0)


def _macro_f1_from_ids(y: np.ndarray, p: np.ndarray, k: int) -> float:
    """Macro-F1 for integer labels 0..k-1 (fast, for bootstrap loops)."""
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
    return float(f1.mean())


def paired_bootstrap(y_true, preds_a, preds_b, labels: list[str], n_samples: int = 1000, seed: int = 42,
                     level: float = 0.95) -> dict:
    """Is model B better than model A on the same tweets?

    preds_a / preds_b are one prediction list, or a list of them (one per seed). Each
    resample draws tweets with replacement and scores both sides on the *same* tweets,
    averaging over seeds; the spread of (B - A) gives the interval. Pairing removes
    the "which tweets happened to be in the set" noise that two separate intervals keep,
    so it can detect smaller real differences.

    Returns diff (B - A, full set), ci_low, ci_high, and p (share of resamples with B - A <= 0).
    """
    index = {l: i for i, l in enumerate(labels)}
    y = np.array([index[v] for v in y_true])

    def as_ids(preds):
        preds = list(preds)
        runs = preds if preds and not isinstance(preds[0], str) else [preds]
        return [np.array([index[v] for v in run]) for run in runs]

    A, B, k = as_ids(preds_a), as_ids(preds_b), len(labels)
    score = lambda runs, idx: np.mean([_macro_f1_from_ids(y[idx], r[idx], k) for r in runs])
    full = np.arange(len(y))
    diff = score(B, full) - score(A, full)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_samples)
    for i in range(n_samples):
        idx = rng.integers(0, len(y), len(y))
        diffs[i] = score(B, idx) - score(A, idx)
    alpha = (1 - level) / 2
    return {"diff": float(diff), "ci_low": float(np.quantile(diffs, alpha)),
            "ci_high": float(np.quantile(diffs, 1 - alpha)), "p": float((diffs <= 0).mean())}


def find_predictions(cfg: dict, model_prefix: str, split: str, approach: str = "A") -> list[Path]:
    """All saved prediction files for one model and approach (one per seed), oldest first."""
    folder = Path(cfg["paths"]["predictions_dir"])
    return sorted(folder.glob(f"{model_prefix}_{approach}_*_{split}.csv")) if folder.exists() else []
