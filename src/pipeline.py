"""BhashaMix inference: everything the app shows for one sentence or a file of sentences.

    text -> tokens -> word language tags -> (Hindi words to Devanagari) -> sentiment models

The app bundle (built by notebook 09 and uploaded to the Hugging Face Hub) holds the
small models; MuRIL is loaded from the Hub repo root:

    app_models/
        app_meta.json          labels, low-confidence thresholds, scores, library versions
        tagger/                Part 5 token tagger
        tfidf_logreg.joblib    Part 3 TF-IDF + Logistic Regression (Approach A)
        char_lstm_A/           Part 4b char BiLSTM + attention on text as typed
        char_lstm_B/           the same model trained on Hindi-in-Devanagari text (Part 8a)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

MODELS = {
    "muril": {"name": "MuRIL", "approaches": ["A"]},
    "char_lstm": {"name": "Char BiLSTM + attention", "approaches": ["A", "B", "C"]},
    "tfidf": {"name": "TF-IDF + LogReg", "approaches": ["A"]},
}
APPROACHES = {"A": "A · as typed", "B": "B · Hindi words in Devanagari", "C": "C · average of A and B"}
STYLE_NAMES = {
    "english": "English",
    "romanized_hindi": "Romanized Hindi",
    "native_hindi": "Hindi in Devanagari",
    "code_mixed_roman": "Code-mixed (Roman script)",
    "code_mixed_native": "Code-mixed (with Devanagari)",
    "other": "No Hindi or English words",
}
TAG_NAMES = {"Hin": "Hindi", "Eng": "English", "O": "Other"}
# Models compared in the "do the models agree?" panel: (model, approach)
AGREEMENT = [("muril", "A"), ("tfidf", "A"), ("char_lstm", "A"), ("char_lstm", "B")]


# --------------------------------------------------------------------------- saving and loading models

def save_lstm(fit: dict, folder: Path, params: dict, cfg: dict) -> Path:
    """A trained (char) BiLSTM from experiments.fit_lstm, with what is needed to rebuild it."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(fit["model"].cpu().state_dict(), folder / "model.pt")
    fit["vocab"].save(folder / "vocab.json")
    if fit["cvocab"] is not None:
        fit["cvocab"].save(folder / "char_vocab.json")
    meta = {"model_type": fit["model_type"], "token_col": fit["token_col"],
            "params": {k: v for k, v in params.items() if not k.startswith("_")},
            "lstm": {k: cfg["lstm"][k] for k in ("hidden_dim", "num_layers", "max_len")},
            "lstm_tuning": {k: cfg["lstm_tuning"][k] for k in ("char_embed_dim", "char_filters", "char_kernel", "max_word_len")}}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return folder


def load_lstm(folder: Path, device="cpu") -> dict:
    from src.dataset import CharVocab, Vocab
    from src.experiments import build_lstm

    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    vocab = Vocab.load(folder / "vocab.json")
    cvocab = CharVocab.load(folder / "char_vocab.json") if (folder / "char_vocab.json").exists() else None
    model = build_lstm(meta["model_type"], vocab, cvocab, meta["params"], meta["lstm"], meta["lstm_tuning"], 3)
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu"))
    model.to(device).eval()
    return {"model": model, "vocab": vocab, "cvocab": cvocab, "model_type": meta["model_type"],
            "token_col": meta["token_col"], "meta": meta}


@torch.no_grad()
def lstm_run(fit: dict, token_lists, max_len: int, max_word_len: int, labels: list[str], device="cpu",
             attention: bool = False, batch_size: int = 256):
    """Probabilities (and attention weights per token) for token lists. Empty lists are not allowed."""
    from torch.utils.data import DataLoader

    from src.dataset import SentimentDataset, collate
    from src.train import predict

    token_lists = [list(t) for t in token_lists]
    ds = SentimentDataset(token_lists, [labels[0]] * len(token_lists), fit["vocab"], labels, max_len,
                          char_vocab=fit["cvocab"], max_word_len=max_word_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        collate_fn=lambda b, p=fit["vocab"].pad_id: collate(b, p))
    out = predict(fit["model"].to(device), loader, device, return_attention=attention)
    return (out["proba"], out.get("attention")) if attention else out["proba"]


def download_bundle(cfg: dict, token: str | None = None) -> Path:
    """The app_models/ folder from the Hub repo in config (app.hub_repo, else transformer.hub_repo)."""
    from huggingface_hub import snapshot_download

    repo = cfg.get("app", {}).get("hub_repo") or cfg["transformer"]["hub_repo"]
    sub = cfg.get("app", {}).get("bundle_dir", "app_models")
    local = snapshot_download(repo, allow_patterns=[f"{sub}/*", f"{sub}/**"], token=token)
    return Path(local) / sub


def load_muril(source: str | Path, token: str | None = None, device="cpu", dtype: str | None = None):
    """MuRIL tokenizer and model. dtype="bfloat16" halves its memory (about 950 MB -> 475 MB),
    which is what lets it fit on Streamlit Community Cloud's free tier."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(source, token=token)
    kw = {"dtype": getattr(torch, dtype)} if dtype and dtype != "float32" else {}
    model = AutoModelForSequenceClassification.from_pretrained(source, token=token, **kw).to(device).eval()
    return tok, model


# --------------------------------------------------------------------------- the pipeline

class KeepRoman:
    """Stand-in transliterator that returns every word unchanged (used if IndicXlit cannot load)."""

    def translit_scored(self, words, topk=1):
        return [([w], [0.0]) for w in words]


class BhashaMix:
    """Load once, then call analyze(text) or predict_batch(texts)."""

    def __init__(self, cfg: dict, bundle: Path, muril=None, transliterator=None, device="cpu"):
        import joblib

        from src.tagger import Tagger
        from src.transliterate import HindiFrequency, SpanTransliterator, load_transliterator

        self.cfg, self.bundle, self.device = cfg, Path(bundle), torch.device(device)
        self.meta = json.loads((self.bundle / "app_meta.json").read_text(encoding="utf-8"))
        self.labels = self.meta["labels"]
        self.pcfg = cfg.get("preprocessing", {})
        self.tagger = Tagger.load(self.bundle / "tagger", device)
        self.tfidf = joblib.load(self.bundle / "tfidf_logreg.joblib")
        self.lstm = {ap: load_lstm(self.bundle / f"char_lstm_{ap}", device)
                     for ap in ("A", "B") if (self.bundle / f"char_lstm_{ap}").exists()}
        self.muril_tok, self.muril = muril if muril is not None else (None, None)
        T = cfg["transliteration"]
        self.translit_error = None
        if transliterator is None:
            try:
                transliterator = load_transliterator(cfg)
            except Exception as e:                       # the app still works; normalized text = original
                self.translit_error = f"{type(e).__name__}: {str(e)[:200]}"
                transliterator = KeepRoman()
        self.span = SpanTransliterator(transliterator,
                                       HindiFrequency(T["lang"]) if T["rescore"] else None, lam=T["rescore_lambda"],
                                       topk=T["topk"], min_len=T["min_word_len"], skip_no_vowel=T["skip_no_vowel"],
                                       short_len=T["short_word_len"], short_needs_known=T["short_needs_known"])

    # ---------------------------------------------------------------- what is available
    def available(self) -> dict:
        """{model key: [approaches]} for the models this bundle (and MuRIL) can run."""
        out = {}
        if self.muril is not None:
            out["muril"] = ["A"]
        if "A" in self.lstm:
            out["char_lstm"] = ["A"] + (["B", "C"] if "B" in self.lstm else [])
        out["tfidf"] = ["A"]
        return out

    # ---------------------------------------------------------------- text processing
    def preprocess_many(self, texts) -> list[dict]:
        from src.codemix import has_devanagari
        from src.experiments import guess_tags, simple_tokenize
        from src.preprocessing import clean_tokens

        cleaned = []
        for text in texts:
            raw = simple_tokenize(text)
            toks, _, _ = clean_tokens(raw, guess_tags(raw), self.pcfg)
            cleaned.append(toks)
        non_empty = [t for t in cleaned if t]
        tagged = iter(self.tagger.tag_batch(non_empty) if non_empty else [])
        out = []
        for toks in cleaned:
            tags = next(tagged) if toks else []
            tags = ["Hin" if has_devanagari(t) else g for t, g in zip(toks, tags)]   # Devanagari is Hindi
            out.append({"tokens": toks, "tags": tags})
        return out

    def normalize_many(self, items: list[dict]) -> None:
        """Add the Approach B tokens (Hindi words in Devanagari) to each item, in place."""
        self.span.prepare([it["tokens"] for it in items], [it["tags"] for it in items])
        for it in items:
            it["norm"] = self.span.normalize(list(it["tokens"]), list(it["tags"]))

    def views(self, it: dict, approach: str) -> tuple[list[str], str, str]:
        from src.preprocessing import to_transformer_text

        toks = it["norm"] if approach == "B" else it["tokens"]
        return toks, " ".join(toks), to_transformer_text(toks, self.pcfg)

    # ---------------------------------------------------------------- models
    def _proba(self, model: str, approach: str, items: list[dict], attention: bool = False):
        """Probabilities [N, 3] for non-empty items (and LSTM attention if asked)."""
        from src.calibration import softmax
        from src.experiments import tfidf_proba
        from src.transformer import make_text_loaders, predict_logits

        if approach == "C":
            pa = self._proba(model, "A", items, attention)
            pb = self._proba(model, "B", items)
            return ((pa[0] + pb) / 2, pa[1]) if attention else (pa + pb) / 2
        if model == "tfidf":
            return tfidf_proba(self.tfidf, [self.views(it, "A")[1] for it in items], self.labels)
        if model == "char_lstm":
            lc, tc = self.cfg["lstm"], self.cfg["lstm_tuning"]
            return lstm_run(self.lstm[approach], [self.views(it, approach)[0] for it in items], lc["max_len"],
                            tc["max_word_len"], self.labels, self.device, attention=attention)
        if model == "muril":
            t = self.cfg["transformer"]
            df = pd.DataFrame({"text": [self.views(it, approach)[2] for it in items], "label": self.labels[0]})
            loader = make_text_loaders({"x": df}, "text", self.muril_tok, self.labels, t["max_len"], 16, 0)["x"]
            logits, _ = predict_logits(self.muril, loader, self.device, fp16=False)
            return softmax(logits, self.meta.get("temperature", {}).get("muril", 1.0))
        raise ValueError(f"unknown model {model}")

    def threshold(self, model: str) -> float:
        return float(self.meta.get("thresholds", {}).get(model, 0.5))

    # ---------------------------------------------------------------- one sentence
    def analyze(self, text: str, model: str = "muril", approach: str = "A") -> dict:
        from src.codemix import code_mixing_index, lang_counts, writing_style

        if model not in self.available():
            model = next(iter(self.available()))
        if approach not in self.available()[model]:
            approach = "A"
        timings = {}
        t0 = time.perf_counter()
        it = self.preprocess_many([text])[0]
        timings["cleaning + word tags"] = (time.perf_counter() - t0) * 1000
        if not it["tokens"]:
            return {"error": "No words left after cleaning. Type a sentence in Hinglish, English or Hindi."}
        t0 = time.perf_counter()
        self.normalize_many([it])
        timings["transliteration"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        proba = self._proba(model, approach, [it])[0]
        timings[f"sentiment ({MODELS[model]['name']})"] = (time.perf_counter() - t0) * 1000

        # Word importance always comes from the char BiLSTM's attention (approach A unless B was chosen)
        attn_ap = "B" if (model == "char_lstm" and approach == "B") else "A"
        attention, attn_tokens = None, None
        if "A" in self.lstm:
            _, attns = self._proba("char_lstm", attn_ap, [it], attention=True)
            attn_tokens = self.views(it, attn_ap)[0][: self.cfg["lstm"]["max_len"]]
            attention = [float(a) for a in attns[0]] if attns else None

        agreement = []
        avail = self.available()
        for m, ap in AGREEMENT:
            if m in avail and ap in avail[m]:
                p = proba if (m, ap) == (model, approach) else self._proba(m, ap, [it])[0]
                agreement.append({"model": MODELS[m]["name"], "approach": ap, "label": self.labels[int(p.argmax())],
                                  "confidence": float(p.max()), "chosen": (m, ap) == (model, approach)})

        counts = lang_counts(it["tags"])
        conf = float(proba.max())
        return {
            "model": model, "approach": approach, "tokens": it["tokens"], "tags": it["tags"], "norm": it["norm"],
            "label": self.labels[int(proba.argmax())], "confidence": conf,
            "low_confidence": conf < self.threshold(model), "threshold": self.threshold(model),
            "proba": {l: float(p) for l, p in zip(self.labels, proba)},
            "counts": counts, "cmi": code_mixing_index(it["tags"]),
            "style": STYLE_NAMES[writing_style(it["tokens"], it["tags"])],
            "attention": attention, "attention_tokens": attn_tokens, "attention_approach": attn_ap,
            "agreement": agreement, "timings": timings, "total_ms": sum(timings.values()),
        }

    # ---------------------------------------------------------------- many sentences
    def predict_batch(self, texts, model: str = "muril", approach: str = "A", batch_size: int = 64) -> pd.DataFrame:
        from src.codemix import code_mixing_index, lang_counts, writing_style

        texts = ["" if pd.isna(t) else str(t) for t in texts]
        rows = [{"text": t} for t in texts]
        for start in range(0, len(texts), batch_size):
            chunk = list(range(start, min(start + batch_size, len(texts))))
            items = self.preprocess_many([texts[i] for i in chunk])
            if approach in ("B", "C"):
                self.normalize_many(items)
            keep = [k for k, it in enumerate(items) if it["tokens"]]
            proba = self._proba(model, approach, [items[k] for k in keep]) if keep else np.zeros((0, 3))
            for k, p in zip(keep, proba):
                rows[chunk[k]].update({"prediction": self.labels[int(p.argmax())], "confidence": round(float(p.max()), 4),
                                       **{f"prob_{l}": round(float(v), 4) for l, v in zip(self.labels, p)}})
            for k, it in enumerate(items):
                c = lang_counts(it["tags"])
                rows[chunk[k]].update({"writing_style": STYLE_NAMES[writing_style(it["tokens"], it["tags"])],
                                       "cmi": round(code_mixing_index(it["tags"]), 1),
                                       "hindi_words": c["Hin"], "english_words": c["Eng"], "other_tokens": c["O"]})
        df = pd.DataFrame(rows)
        for col in ["prediction", "confidence"] + [f"prob_{l}" for l in self.labels]:
            if col not in df:
                df[col] = np.nan
        return df[["text", "prediction", "confidence"] + [f"prob_{l}" for l in self.labels]
                  + ["writing_style", "cmi", "hindi_words", "english_words", "other_tokens"]]


# --------------------------------------------------------------------------- building the bundle (notebook 09)

def write_bundle(folder: Path, cfg: dict, tfidf, lstm_fits: dict, lstm_params: dict, tagger_dir: Path, meta: dict) -> Path:
    """Save everything the app needs except MuRIL into one folder (uploaded to the Hub as app_models/)."""
    import shutil

    import joblib

    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    joblib.dump(tfidf, folder / "tfidf_logreg.joblib")
    for ap, fit in lstm_fits.items():
        save_lstm(fit, folder / f"char_lstm_{ap}", lstm_params, cfg)
    shutil.copytree(tagger_dir, folder / "tagger")
    (folder / "app_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return folder


def library_versions() -> dict:
    """Versions to pin in the Space, so saved models load the same way they were saved."""
    import sys
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": f"{sys.version_info.major}.{sys.version_info.minor}"}
    for pkg in ["torch", "transformers", "tokenizers", "scikit-learn", "numpy", "ctranslate2", "emoji", "ftfy",
                "wordfreq", "huggingface_hub", "pandas"]:
        try:
            out[pkg] = version(pkg).split("+")[0]
        except PackageNotFoundError:
            pass
    return out
