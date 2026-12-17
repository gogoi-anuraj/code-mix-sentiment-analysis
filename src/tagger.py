"""Token-level language tagging: label every word Hin, Eng or O.

Why it exists: Part 6 transliterates only the Hindi words of a tweet into
Devanagari and keeps English words as they are. The tagger decides which is
which. The app also uses its tags for word highlighting, the writing-style
label and the Code-Mixing Index.

Three taggers, simplest first:

RuleDictTagger      (baseline 1)
    Symbols, emojis and placeholders -> O; Devanagari -> Hin; any other word
    gets the tag it most often had in training; unseen words get the most
    common tag. No learning beyond counting.

CharNgramTagger     (baseline 2)
    Logistic regression on each word's character n-grams. Handles unseen
    spellings ("bahuttt", "bhot"), but sees one word at a time, so "me" (Hindi
    "in" vs English "me") cannot be told apart.

BiLSTMTagger        (the neural tagger)
    Word embedding + char-CNN (spelling) -> BiLSTM (context in both directions)
    -> one prediction per word. Context is what can separate "main" (Hindi "I")
    from "main" (English "main road").

Metrics that matter downstream: the share of Latin-script words tagged
correctly (those are the transliteration decisions), and two error rates:
    eng_as_hin : English words tagged Hin -> would be wrongly transliterated
    hin_as_eng : Hindi words tagged Eng   -> would be missed
"""

from __future__ import annotations

import copy
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.codemix import has_devanagari
from src.dataset import CharVocab, Vocab
from src.models import CharCNN

TAGS = ["Hin", "Eng", "O"]
PLACEHOLDERS = {"<user>", "<url>"}
LATIN_WORD = re.compile(r"^[a-z]+$")
IGNORE = -100


def is_symbolic(token: str) -> bool:
    """Placeholders and tokens with no letters at all (punctuation, numbers, emojis)."""
    return token in PLACEHOLDERS or not any(ch.isalpha() for ch in token)


def is_latin_word(token: str) -> bool:
    return bool(LATIN_WORD.match(token))


# ---------------------------------------------------------------- baselines ----

class RuleDictTagger:
    name = "rules + dictionary"

    def fit(self, token_lists, tag_lists):
        counts = defaultdict(Counter)
        latin = Counter()
        for toks, tags in zip(token_lists, tag_lists):
            for t, g in zip(toks, tags):
                counts[t][g] += 1
                if is_latin_word(t):
                    latin[g] += 1
        self.lookup = {t: c.most_common(1)[0][0] for t, c in counts.items()}
        self.default = latin.most_common(1)[0][0] if latin else "Hin"
        return self

    def tag(self, tokens: list[str]) -> list[str]:
        out = []
        for t in tokens:
            if is_symbolic(t):
                out.append("O")
            elif has_devanagari(t):
                out.append("Hin")
            else:
                out.append(self.lookup.get(t, self.default))
        return out


class CharNgramTagger:
    name = "char n-gram LogReg"

    def __init__(self, C: float = 3.0, ngram_range=(1, 4), seed: int = 42):
        self.C, self.ngram_range, self.seed = C, ngram_range, seed

    def fit(self, token_lists, tag_lists):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        pairs = Counter((t, g) for toks, tags in zip(token_lists, tag_lists)
                        for t, g in zip(toks, tags) if not is_symbolic(t) and not has_devanagari(t))
        words = [t for t, _ in pairs]
        labels = [g for _, g in pairs]
        weights = np.array(list(pairs.values()), dtype=float)
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=self.ngram_range, lowercase=False, sublinear_tf=True)
        X = self.vec.fit_transform(words)
        self.clf = LogisticRegression(C=self.C, max_iter=3000, random_state=self.seed)
        self.clf.fit(X, labels, sample_weight=weights)
        return self

    def tag(self, tokens: list[str]) -> list[str]:
        out = ["O" if is_symbolic(t) else ("Hin" if has_devanagari(t) else None) for t in tokens]
        todo = [i for i, g in enumerate(out) if g is None]
        if todo:
            pred = self.clf.predict(self.vec.transform([tokens[i] for i in todo]))
            for i, g in zip(todo, pred):
                out[i] = g
        return out


# ------------------------------------------------------------ neural tagger ----

class TagDataset(Dataset):
    def __init__(self, token_lists, tag_lists, vocab: Vocab, cvocab: CharVocab, tags: list[str],
                 max_len: int = 128, max_word_len: int = 20):
        token_lists = [list(t)[:max_len] or ["<unk>"] for t in token_lists]
        self.ids = [vocab.encode(t, max_len) for t in token_lists]
        self.chars = [[cvocab.encode(w, max_word_len) for w in t] for t in token_lists]
        index = {g: i for i, g in enumerate(tags)}
        if tag_lists is None:
            self.tags = [[IGNORE] * len(i) for i in self.ids]
        else:
            self.tags = [[index[g] for g in list(gs)[:max_len]] or [IGNORE] for gs in tag_lists]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], self.chars[i], self.tags[i]


def collate_tags(batch, pad_id: int = 0):
    """-> ((ids [B, T], chars [B, T, W]), lengths [B], tags [B, T] with -100 on padding)."""
    lengths = torch.tensor([len(ids) for ids, _, _ in batch], dtype=torch.long)
    B, T = len(batch), int(lengths.max())
    W = max(len(w) for _, chars, _ in batch for w in chars)
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    chars = torch.zeros((B, T, W), dtype=torch.long)
    tags = torch.full((B, T), IGNORE, dtype=torch.long)
    for b, (i, c, g) in enumerate(batch):
        ids[b, : len(i)] = torch.tensor(i)
        tags[b, : len(g)] = torch.tensor(g)
        for t, w in enumerate(c):
            chars[b, t, : len(w)] = torch.tensor(w)
    return (ids, chars), lengths, tags


def make_tag_loaders(frames: dict, vocab: Vocab, cvocab: CharVocab, tags: list[str], batch_size: int,
                     seed: int, max_len: int = 128, max_word_len: int = 20,
                     token_col: str = "tokens_clean", tag_col: str = "tags_clean") -> dict:
    loaders = {}
    for split, df in frames.items():
        ds = TagDataset(df[token_col], df[tag_col] if tag_col in df else None, vocab, cvocab, tags,
                        max_len, max_word_len)
        g = torch.Generator().manual_seed(seed)
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"), generator=g,
                                    collate_fn=lambda b, p=vocab.pad_id: collate_tags(b, p))
    return loaders


class BiLSTMTagger(nn.Module):
    def __init__(self, vocab_size: int, n_chars: int, n_tags: int = 3, word_dim: int = 100,
                 char_dim: int = 30, char_filters: int = 50, char_kernel: int = 3, hidden_dim: int = 128,
                 dropout: float = 0.3, word_dropout: float = 0.1, pad_id: int = 0, unk_id: int = 1):
        super().__init__()
        self.pad_id, self.unk_id, self.word_dropout = pad_id, unk_id, word_dropout
        self.embedding = nn.Embedding(vocab_size, word_dim, padding_idx=pad_id)
        self.char_cnn = CharCNN(n_chars, char_dim, char_filters, char_kernel)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(word_dim + char_filters, hidden_dim, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden_dim, n_tags)

    def forward(self, inputs, lengths):
        from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

        ids, chars = inputs
        if self.training and self.word_dropout > 0:
            drop = (torch.rand(ids.shape, device=ids.device) < self.word_dropout) & (ids != self.pad_id)
            ids = ids.masked_fill(drop, self.unk_id)
        x = self.dropout(torch.cat([self.embedding(ids), self.char_cnn(chars)], dim=-1))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.size(1))
        return self.out(self.dropout(out))                                     # [B, T, n_tags]


@torch.no_grad()
def predict_tag_ids(model: nn.Module, loader, device) -> list[list[int]]:
    model.eval()
    out = []
    for (ids, chars), lengths, _ in loader:
        logits = model((ids.to(device), chars.to(device)), lengths)
        pred = logits.argmax(-1).cpu()
        out.extend(pred[b, : int(L)].tolist() for b, L in enumerate(lengths))
    return out


def _flat_macro_f1(gold_ids, pred_ids, n_tags):
    from sklearn.metrics import f1_score

    g, p = [], []
    for gold_row, pred_row in zip(gold_ids, pred_ids):
        for gold_tag, pred_tag in zip(gold_row, pred_row):
            if gold_tag != IGNORE:
                g.append(gold_tag)
                p.append(pred_tag)
    return f1_score(g, p, labels=list(range(n_tags)), average="macro", zero_division=0)


def train_tagger(model: nn.Module, loaders: dict, device, *, epochs: int = 20, lr: float = 1e-3,
                 grad_clip: float = 1.0, patience: int = 4, verbose: bool = True):
    """Early stopping on validation token Macro-F1 (Hin / Eng / O)."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE)
    n_tags = model.out.out_features
    gold_val = [list(g) for g in loaders["val"].dataset.tags]
    best_f1, best_state, best_epoch, waited, history = -1.0, None, 0, 0, []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total, n = 0.0, 0
        for (ids, chars), lengths, tags in loaders["train"]:
            ids, chars, tags = ids.to(device), chars.to(device), tags.to(device)
            opt.zero_grad()
            logits = model((ids, chars), lengths)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tags.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            k = int((tags != IGNORE).sum())
            total += loss.item() * k
            n += k
        pred_val = predict_tag_ids(model, loaders["val"], device)
        f1 = _flat_macro_f1(gold_val, pred_val, n_tags)
        history.append({"epoch": epoch, "train_loss": total / max(1, n), "val_macro_f1": f1,
                        "seconds": time.time() - t0})
        improved = f1 > best_f1
        if improved:
            best_f1, best_epoch, waited, best_state = f1, epoch, 0, copy.deepcopy(model.state_dict())
        else:
            waited += 1
        if verbose:
            print(f"  epoch {epoch:2d}  train loss {total / max(1, n):.3f}  val token Macro-F1 {f1 * 100:5.2f}"
                  f"  ({time.time() - t0:.0f}s){' *' if improved else ''}")
        if waited >= patience:
            if verbose:
                print(f"  early stop; best epoch {best_epoch}")
            break
    model.load_state_dict(best_state)
    return model, history


# ------------------------------------------------------------------ metrics ----

def tag_metrics(gold_lists, pred_lists, token_lists, train_words: set | None = None,
                tags: list[str] = TAGS) -> dict:
    """Token-level scores, plus the subsets that matter for transliteration."""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    rows = [(t, g, p) for toks, gs, ps in zip(token_lists, gold_lists, pred_lists)
            for t, g, p in zip(toks, gs, ps)]
    toks = [r[0] for r in rows]
    gold = np.array([r[1] for r in rows])
    pred = np.array([r[2] for r in rows])
    _, _, f, _ = precision_recall_fscore_support(gold, pred, labels=tags, zero_division=0)
    m = {"tokens": len(rows), "accuracy": accuracy_score(gold, pred), "macro_f1": float(np.mean(f))}
    for tag, val in zip(tags, f):
        m[f"f1_{tag}"] = float(val)

    latin = np.array([is_latin_word(t) for t in toks]) & np.isin(gold, ["Hin", "Eng"])
    if latin.any():
        m["latin_words"] = int(latin.sum())
        m["latin_accuracy"] = float((gold[latin] == pred[latin]).mean())
        eng, hin = latin & (gold == "Eng"), latin & (gold == "Hin")
        m["eng_as_hin"] = float((pred[eng] == "Hin").mean()) if eng.any() else np.nan
        m["hin_as_eng"] = float((pred[hin] == "Eng").mean()) if hin.any() else np.nan
    if train_words is not None:
        unseen = latin & np.array([t not in train_words for t in toks])
        m["unseen_latin_words"] = int(unseen.sum())
        m["unseen_accuracy"] = float((gold[unseen] == pred[unseen]).mean()) if unseen.any() else np.nan
    return m


def log_tagger_result(cfg: dict, row: dict) -> pd.DataFrame:
    path = Path(cfg["paths"]["results_dir"]) / "tagger_results.csv"
    new = pd.DataFrame([row])
    log = pd.concat([pd.read_csv(path), new], ignore_index=True) if path.exists() else new
    log.to_csv(path, index=False)
    return log


# --------------------------------------------------------- inference wrapper ----

class Tagger:
    """A trained BiLSTM tagger with its vocabularies, ready to tag token lists."""

    def __init__(self, model: BiLSTMTagger, vocab: Vocab, cvocab: CharVocab, tags: list[str],
                 max_word_len: int = 20, device="cpu"):
        self.model, self.vocab, self.cvocab, self.tags = model.to(device).eval(), vocab, cvocab, tags
        self.max_word_len, self.device = max_word_len, device

    def tag_batch(self, token_lists: list[list[str]], batch_size: int = 64) -> list[list[str]]:
        empty = [i for i, t in enumerate(token_lists) if not t]
        ds = TagDataset([t or ["<unk>"] for t in token_lists], None, self.vocab, self.cvocab, self.tags,
                        max_len=10_000, max_word_len=self.max_word_len)
        loader = DataLoader(ds, batch_size=batch_size, collate_fn=lambda b: collate_tags(b, self.vocab.pad_id))
        out = [[self.tags[i] for i in row] for row in predict_tag_ids(self.model, loader, self.device)]
        for i in empty:
            out[i] = []
        return out

    def tag(self, tokens: list[str]) -> list[str]:
        return self.tag_batch([tokens])[0]

    def save(self, folder: Path, config: dict) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.vocab.save(folder / "tagger_vocab.json")
        self.cvocab.save(folder / "tagger_char_vocab.json")
        path = folder / "tagger.pt"
        torch.save({"state_dict": self.model.state_dict(), "config": config, "tags": self.tags}, path)
        return path

    @classmethod
    def load(cls, folder: Path, device="cpu") -> "Tagger":
        folder = Path(folder)
        ckpt = torch.load(folder / "tagger.pt", map_location=device, weights_only=False)
        vocab = Vocab.load(folder / "tagger_vocab.json")
        cvocab = CharVocab.load(folder / "tagger_char_vocab.json")
        model = build_tagger(len(vocab), len(cvocab), ckpt["config"], len(ckpt["tags"]), vocab)
        model.load_state_dict(ckpt["state_dict"])
        return cls(model, vocab, cvocab, ckpt["tags"], ckpt["config"].get("max_word_len", 20), device)


def build_tagger(vocab_size: int, n_chars: int, tcfg: dict, n_tags: int, vocab: Vocab) -> BiLSTMTagger:
    return BiLSTMTagger(vocab_size, n_chars, n_tags, word_dim=tcfg["word_embed_dim"],
                        char_dim=tcfg["char_embed_dim"], char_filters=tcfg["char_filters"],
                        char_kernel=tcfg["char_kernel"], hidden_dim=tcfg["hidden_dim"],
                        dropout=tcfg["dropout"], word_dropout=tcfg["word_dropout"],
                        pad_id=vocab.pad_id, unk_id=vocab.unk_id)


def ensure_tagger(cfg: dict, data: dict | None = None, device=None, verbose: bool = True) -> Tagger:
    """Load models/tagger/tagger.pt, or train one (seed from config) and save it.

    Later notebooks call this, so they do not depend on Part 5's Kaggle output.
    """
    from src.preprocessing import ensure_clean
    from src.utils import get_device, set_seed

    device = device or get_device()
    folder = Path(cfg["paths"]["models_dir"]) / "tagger"
    if (folder / "tagger.pt").exists():
        return Tagger.load(folder, device)
    tcfg = cfg["tagger"]
    data = data or ensure_clean(cfg, verbose=verbose)
    seed = cfg["project"]["seed"]
    set_seed(seed)
    vocab = Vocab.build(data["train"]["tokens_clean"], min_freq=tcfg["min_word_freq"])
    cvocab = CharVocab.build(data["train"]["tokens_clean"], min_freq=tcfg["char_min_freq"])
    loaders = make_tag_loaders({"train": data["train"], "val": data["val"]}, vocab, cvocab, tcfg["tags"],
                               tcfg["batch_size"], seed, tcfg["max_len"], tcfg["max_word_len"])
    model = build_tagger(len(vocab), len(cvocab), tcfg, len(tcfg["tags"]), vocab)
    if verbose:
        print("Training the token tagger (no saved tagger found)...")
    model, _ = train_tagger(model, loaders, device, epochs=tcfg["epochs"], lr=tcfg["lr"],
                            patience=tcfg["patience"], verbose=verbose)
    tagger = Tagger(model, vocab, cvocab, tcfg["tags"], tcfg["max_word_len"], device)
    tagger.save(folder, tcfg)
    return tagger
