"""train any model on any input view, and score it on any texts.

The transliteration experiment trains the same model on several views of the
same tweets:

    A      text as typed (cleaned)                         tokens_clean / text_clean / text_transformer
    B      Hindi words in Devanagari, tags from our tagger  tokens_norm_pred / text_norm_pred / ...
    Bgold  same, with the gold SentiMix tags (oracle)       tokens_norm_gold / text_norm_gold / ...
    C      average of the A and B probabilities             (no training of its own)

VIEWS maps each approach to its columns, so one loop covers every combination.
The same helpers score external texts (IndicSentiment reviews, perturbed tweets).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

VIEWS = {
    "A": {"tokens": "tokens_clean", "text": "text_clean", "transformer": "text_transformer"},
    "B": {"tokens": "tokens_norm_pred", "text": "text_norm_pred", "transformer": "text_transformer_norm_pred"},
    "Bgold": {"tokens": "tokens_norm_gold", "text": "text_norm_gold", "transformer": "text_transformer_norm_gold"},
}
APPROACH_NAMES = {"A": "A · as typed", "B": "B · Hindi in Devanagari", "Bgold": "B with gold tags (oracle)",
                  "C": "C · average of A and B"}


# --------------------------------------------------------------------------- settings from earlier parts

def params_from_log(cfg: dict, model: str, part: str, note: str = "final", defaults: dict | None = None) -> dict:
    """Settings an earlier part chose (stored in the results log), or the defaults if not found.

    Returns the defaults updated with the logged params, plus "_source" saying where they came from.
    """
    out = dict(defaults or {})
    path = Path(cfg["paths"]["results_log"])
    if path.exists():
        log = pd.read_csv(path)
        rows = log[(log["model"] == model) & (log["part"].astype(str) == str(part))
                   & log["notes"].fillna("").str.contains(note)]
        if len(rows):
            logged = json.loads(rows.iloc[-1]["params"] or "{}")
            out.update({k: v for k, v in logged.items() if k in out or not defaults})
            out["_source"] = f"results log (Part {part}, {rows.iloc[-1]['run_id']})"
            return out
    out["_source"] = "config defaults (not found in the results log)"
    return out


# --------------------------------------------------------------------------- TF-IDF

def fit_tfidf(texts, labels, model: str, C: float, features: str, bcfg: dict, seed: int = 42):
    from src.baselines import build_model

    return build_model(model, C=C, seed=seed, features=features, bcfg=bcfg).fit(list(texts), list(labels))


def tfidf_proba(pipe, texts, label_names: list[str]) -> np.ndarray:
    """Class probabilities in label_names order (Logistic Regression only)."""
    proba = pipe.predict_proba(list(texts))
    order = [list(pipe.classes_).index(l) for l in label_names]
    return proba[:, order]


# --------------------------------------------------------------------------- LSTMs

def build_lstm(model_type: str, vocab, cvocab, params: dict, lcfg: dict, ccfg: dict, n_classes: int):
    from src.models import LSTMClassifier

    kw = dict(embed_dim=int(params["embed_dim"]), hidden_dim=lcfg["hidden_dim"], num_layers=lcfg["num_layers"],
              dropout=float(params["dropout"]), word_dropout=float(params.get("word_dropout", 0.0)),
              pad_id=vocab.pad_id, unk_id=vocab.unk_id)
    if model_type.startswith("char"):
        kw.update(n_chars=len(cvocab), char_dim=ccfg["char_embed_dim"], char_filters=ccfg["char_filters"],
                  char_kernel=ccfg["char_kernel"])
    return LSTMClassifier(len(vocab), num_classes=n_classes, variant=model_type, **kw)


def fit_lstm(frames: dict, token_col: str, model_type: str, params: dict, cfg: dict, seed: int, device,
             verbose: bool = False) -> dict:
    """Vocabularies from this view's training tokens, then train with early stopping on validation."""
    from src.dataset import CharVocab, Vocab, make_loaders
    from src.train import train_model
    from src.utils import set_seed

    lcfg, ccfg, labels = cfg["lstm"], cfg["lstm_tuning"], cfg["data"]["labels"]
    train_tokens = frames["train"][token_col]
    vocab = Vocab.build(train_tokens, min_freq=lcfg["min_word_freq"])
    cvocab = CharVocab.build(train_tokens, min_freq=ccfg["char_min_freq"]) if model_type.startswith("char") else None
    set_seed(seed)
    loaders = make_loaders({s: frames[s] for s in ("train", "val")}, vocab, labels, lcfg["max_len"],
                           lcfg["batch_size"], seed=seed, token_col=token_col, char_vocab=cvocab,
                           max_word_len=ccfg["max_word_len"])
    model = build_lstm(model_type, vocab, cvocab, params, lcfg, ccfg, len(labels))
    model, hist = train_model(model, loaders, device, epochs=lcfg["epochs"], lr=lcfg["lr"],
                              grad_clip=lcfg["grad_clip"], patience=lcfg["patience"], verbose=verbose)
    return {"model": model, "vocab": vocab, "cvocab": cvocab, "history": hist, "model_type": model_type,
            "token_col": token_col}


def lstm_proba(fit: dict, token_lists, cfg: dict, device, batch_size: int = 256) -> np.ndarray:
    """Probabilities for any list of token lists (labels are not needed)."""
    from torch.utils.data import DataLoader

    from src.dataset import SentimentDataset, collate
    from src.train import predict

    labels = cfg["data"]["labels"]
    token_lists = [list(t) for t in token_lists]
    ds = SentimentDataset(token_lists, [labels[0]] * len(token_lists), fit["vocab"], labels, cfg["lstm"]["max_len"],
                          char_vocab=fit["cvocab"], max_word_len=cfg["lstm_tuning"]["max_word_len"])
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        collate_fn=lambda b, p=fit["vocab"].pad_id: collate(b, p))
    return predict(fit["model"].to(device), loader, device)["proba"]


# --------------------------------------------------------------------------- MuRIL

def fit_muril(frames: dict, text_col: str, cfg: dict, seed: int, device, verbose: bool = True,
              load_fn=None) -> dict:
    """Fine-tune a fresh MuRIL on one input view (same settings as Part 7)."""
    from src.transformer import load_pretrained, make_text_loaders, train_transformer
    from src.utils import set_seed

    t, labels = cfg["transformer"], cfg["data"]["labels"]
    set_seed(seed)
    tokenizer, model = (load_fn or load_pretrained)(t["model_name"], len(labels), labels)
    view = {s: frames[s] for s in ("train", "val")}
    loaders = make_text_loaders(view, text_col, tokenizer, labels, t["max_len"], t["batch_size"], seed)
    model, hist = train_transformer(model, loaders, device, epochs=t["epochs"], lr=t["lr"],
                                    weight_decay=t["weight_decay"], warmup_ratio=t["warmup_ratio"],
                                    fp16=t["fp16"], grad_clip=t["grad_clip"], patience=t["patience"], verbose=verbose)
    return {"model": model, "tokenizer": tokenizer, "history": hist, "text_col": text_col}


def muril_proba(model, tokenizer, texts, cfg: dict, device, batch_size: int = 64) -> np.ndarray:
    from src.calibration import softmax
    from src.transformer import make_text_loaders, predict_logits

    t, labels = cfg["transformer"], cfg["data"]["labels"]
    df = pd.DataFrame({"text": list(texts), "label": labels[0]})
    loader = make_text_loaders({"x": df}, "text", tokenizer, labels, t["max_len"], batch_size // 2, 0)["x"]
    logits, _ = predict_logits(model.to(device), loader, device, fp16=t["fp16"])
    return softmax(logits)


# --------------------------------------------------------------------------- external text

DEVANAGARI_WORD = re.compile(r"[\u0900-\u0963\u0966-\u097F\w]+|[^\s\w]", re.UNICODE)


def simple_tokenize(text: str) -> list[str]:
    """Words (Devanagari matras kept inside the word) and single punctuation marks.

    Python's \\w does not cover Devanagari vowel signs, so they are listed explicitly;
    the danda (।) is left out so it becomes its own token.
    """
    return DEVANAGARI_WORD.findall(str(text))


def guess_tags(tokens: list[str]) -> list[str]:
    """Script-based tags for text without gold tags: Devanagari -> Hin, Latin letters -> Eng, else O."""
    from src.codemix import has_devanagari

    return ["Hin" if has_devanagari(t) else "Eng" if re.search(r"[A-Za-z]", t) else "O" for t in tokens]


def prepare_external(texts, labels, cfg: dict, ids=None) -> pd.DataFrame:
    """Clean external texts the same way as SentiMix, with every view's columns filled in.

    For Devanagari text the A and B views are identical: the Hindi words are already in
    Devanagari, and Latin words are tagged English, so the transliterator would not touch them.
    """
    from src.preprocessing import clean_tokens, to_transformer_text

    pcfg = cfg.get("preprocessing", {})
    rows = []
    for text in texts:
        toks = simple_tokenize(text)
        ct, cg, _ = clean_tokens(toks, guess_tags(toks), pcfg)
        rows.append((ct, cg, " ".join(ct), to_transformer_text(ct, pcfg)))
    df = pd.DataFrame(rows, columns=["tokens_clean", "tags_clean", "text_clean", "text_transformer"])
    df.insert(0, "id", [str(i) for i in (ids if ids is not None else range(len(df)))])
    df["text"] = list(texts)
    df["label"] = list(labels)
    for name in ("pred", "gold"):
        df[f"tokens_norm_{name}"] = df["tokens_clean"]
        df[f"text_norm_{name}"] = df["text_clean"]
        df[f"text_transformer_norm_{name}"] = df["text_transformer"]
    return df


def load_indicsentiment(cfg: dict, verbose: bool = True) -> pd.DataFrame | None:
    """IndicSentiment Hindi (validation + test files), cleaned; None if it cannot be downloaded."""
    z = cfg["experiments"]["zero_shot"]
    frames = []
    try:
        from huggingface_hub import hf_hub_download

        for split in z["splits"]:
            path = hf_hub_download(z["repo"], f"data/{split}/{z['lang']}.json", repo_type="dataset")
            df = pd.read_json(path, lines=True)
            df["source_split"] = split
            frames.append(df)
    except Exception as e:                                          # offline, gated, renamed ...
        if verbose:
            print("IndicSentiment not available:", type(e).__name__, str(e)[:200])
        return None
    raw = pd.concat(frames, ignore_index=True)
    raw["label"] = raw[z["label_col"]].astype(str).str.strip().str.lower()
    raw = raw[raw["label"].isin(cfg["data"]["labels"]) & raw[z["text_col"]].astype(str).str.strip().astype(bool)]
    raw = raw.drop_duplicates(subset=[z["text_col"]]).reset_index(drop=True)
    df = prepare_external(raw[z["text_col"]].astype(str), raw["label"], cfg,
                          ids=[f"{s}-{i}" for i, s in zip(raw.index, raw["source_split"])])
    if verbose:
        print(f"IndicSentiment {z['lang']}: {len(df)} reviews, labels {df['label'].value_counts().to_dict()}")
    return df


def present_labels(y, labels: list[str]) -> list[str]:
    """Labels that occur in the gold set; Macro-F1 over these (predicting a missing class still counts as wrong)."""
    seen = set(y)
    return [l for l in labels if l in seen]
