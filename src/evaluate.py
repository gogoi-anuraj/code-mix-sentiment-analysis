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
    "accuracy", "macro_f1", "weighted_f1",
    "f1_negative", "f1_neutral", "f1_positive",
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
        log = pd.concat([pd.read_csv(path), new], ignore_index=True)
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
