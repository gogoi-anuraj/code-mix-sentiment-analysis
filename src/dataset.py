"""From cleaned tokens to padded tensors for the LSTM models.

Three pieces:

Vocab
    Maps each word to an integer id. Built from TRAINING tokens only, so the
    validation and test sets cannot leak words into it. Two ids are reserved:
        0 = <pad>  filler that makes tweets in a batch the same length
        1 = <unk>  any word not in the vocabulary (rare or unseen)
    Words seen fewer than min_freq times in train also map to <unk>. That way
    the model learns a useful <unk> embedding instead of meeting it for the
    first time at test.

SentimentDataset
    Turns each tweet into (ids, length, label index), truncated to max_len.

collate
    Pads every tweet in a batch to the longest one IN THAT BATCH (dynamic
    padding), not to max_len. Short batches cost less, and the true lengths
    travel with the batch so the LSTM can skip the padding (see models.py).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

PAD, UNK = "<pad>", "<unk>"


class Vocab:
    def __init__(self, itos: list[str]):
        self.itos = itos
        self.stoi = {w: i for i, w in enumerate(itos)}
        self.pad_id, self.unk_id = self.stoi[PAD], self.stoi[UNK]

    @classmethod
    def build(cls, token_lists, min_freq: int = 2) -> "Vocab":
        counts = Counter(t for toks in token_lists for t in toks)
        words = sorted((w for w, c in counts.items() if c >= min_freq), key=lambda w: (-counts[w], w))
        return cls([PAD, UNK] + words)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str], max_len: int | None = None) -> list[int]:
        ids = [self.stoi.get(t, self.unk_id) for t in tokens]
        if max_len:
            ids = ids[:max_len]
        return ids or [self.unk_id]          # never return an empty sequence

    def decode(self, ids) -> list[str]:
        return [self.itos[i] for i in ids]

    def coverage(self, token_lists) -> float:
        """Share of tokens that are in the vocabulary (not <unk>)."""
        toks = [t for ts in token_lists for t in ts]
        return sum(t in self.stoi for t in toks) / max(1, len(toks))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.itos, ensure_ascii=False))

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        return cls(json.loads(Path(path).read_text()))


class SentimentDataset(Dataset):
    def __init__(self, token_lists, labels, vocab: Vocab, label_names: list[str], max_len: int):
        self.ids = [vocab.encode(list(t), max_len) for t in token_lists]
        index = {name: i for i, name in enumerate(label_names)}
        self.labels = [index[l] for l in labels]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], self.labels[i]


def collate(batch, pad_id: int = 0):
    """Pad to the longest tweet in the batch. Returns ids [B, T], lengths [B], labels [B]."""
    lengths = torch.tensor([len(ids) for ids, _ in batch], dtype=torch.long)
    out = torch.full((len(batch), int(lengths.max())), pad_id, dtype=torch.long)
    for row, (ids, _) in enumerate(batch):
        out[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    labels = torch.tensor([y for _, y in batch], dtype=torch.long)
    return out, lengths, labels


def make_loaders(frames: dict, vocab: Vocab, label_names: list[str], max_len: int,
                 batch_size: int, seed: int, token_col: str = "tokens_clean") -> dict:
    """DataLoaders for every split. Only train is shuffled, with a seeded generator."""
    loaders = {}
    for split, df in frames.items():
        ds = SentimentDataset(df[token_col], df["label"], vocab, label_names, max_len)
        g = torch.Generator().manual_seed(seed)
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=(split == "train"), generator=g,
            collate_fn=lambda b, p=vocab.pad_id: collate(b, p),
        )
    return loaders
