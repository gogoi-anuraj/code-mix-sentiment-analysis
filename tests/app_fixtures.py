"""A tiny but complete app bundle (synthetic data, fake transliterator, tiny BERT) for tests and local runs."""

import random
import sys
import tempfile
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

LABELS = ["negative", "neutral", "positive"]
WORDS = {"positive": (["accha", "badhiya", "mast"], ["love", "great"]),
         "negative": (["bakwas", "ghatiya", "bekar"], ["hate", "worst"]),
         "neutral": (["kal", "aaj", "ghar"], ["news", "match"])}
FILLER = (["yaar", "hai", "bahut"], ["movie", "the"])
DEVA = dict(zip("abcdefghijklmnopqrstuvwxyz", "अबचदएफगहइजकलमनओपकरसतउवववयज"))


def to_deva(word: str) -> str:
    return "".join(DEVA.get(c, c) for c in word.lower())


class FakeEngine:
    """Stands in for IndicXlit (no internet in tests)."""
    def translit_scored(self, words, topk=1):
        return [([to_deva(w)], [0.0]) for w in words]


def synthetic_frames(n: int = 150, seed: int = 0) -> dict:
    rng = random.Random(seed)
    out = {}
    for split in ["train", "val", "test"]:
        rows = []
        for i in range(n):
            lab = LABELS[i % 3]
            hin, eng = WORDS[lab]
            toks = [rng.choice(hin), rng.choice(FILLER[0]), rng.choice(eng), rng.choice(FILLER[1]), rng.choice(hin), "!"]
            tags = ["Hin", "Hin", "Eng", "Eng", "Hin", "O"]
            rows.append({"id": f"{split}{i}", "label": lab, "tokens_clean": toks, "tags_clean": tags,
                         "text_clean": " ".join(toks), "tokens_norm_pred": [to_deva(t) if g == "Hin" else t for t, g in zip(toks, tags)]})
        out[split] = pd.DataFrame(rows)
    return out


def tiny_muril():
    import test_transformer as tt

    words = sorted({w for pair in list(WORDS.values()) + [FILLER] for group in pair for w in group})
    tt.WORDS[:] = words + [to_deva(w) for w in words] + ["user", "http"]
    return tt.tiny_bert(Path(tempfile.mkdtemp()))


def make_bundle(folder: Path, epochs: int = 6):
    """Train tiny models on synthetic data and write an app bundle. Returns (cfg, bundle, (tokenizer, muril))."""
    from src.experiments import fit_lstm, fit_tfidf
    from src.pipeline import library_versions, write_bundle
    from src.tagger import ensure_tagger
    from src.utils import load_config

    folder = Path(folder)
    cfg = load_config()
    cfg["paths"]["models_dir"] = folder / "models"
    cfg["tagger"].update(epochs=3, min_word_freq=1, char_min_freq=1)
    cfg["lstm"].update(epochs=epochs, min_word_freq=1, lr=1e-2, hidden_dim=16)
    cfg["lstm_tuning"].update(char_min_freq=1, char_embed_dim=8, char_filters=8)
    frames = synthetic_frames()
    dev = torch.device("cpu")
    tagger = ensure_tagger(cfg, data=frames, device=dev, verbose=False)
    tfidf = fit_tfidf(frames["train"]["text_clean"], frames["train"]["label"], "logreg", 1.0, "word+char", cfg["baselines"])
    params = {"embed_dim": 16, "dropout": 0.1, "word_dropout": 0.0}
    fits = {ap: fit_lstm(frames, col, "char_bilstm_attn", params, cfg, 42, dev)
            for ap, col in [("A", "tokens_clean"), ("B", "tokens_norm_pred")]}
    meta = {"labels": LABELS, "thresholds": {"muril": 0.5, "char_lstm": 0.5, "tfidf": 0.5},
            "temperature": {"muril": 1.0}, "scores": {}, "versions": library_versions()}
    bundle = write_bundle(folder / "app_models", cfg, tfidf, fits, params, folder / "models" / "tagger", meta)
    tok, model = tiny_muril()
    return cfg, bundle, (tok, model)
