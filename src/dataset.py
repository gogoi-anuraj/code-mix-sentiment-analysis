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

CharVocab (Part 4b)
    The same idea for letters. With a CharVocab, every word also becomes a
    sequence of letter ids, so a word the word vocabulary has never seen
    ("bhut") still arrives with information: its letters, which it shares with
    "bahut". A batch then carries (word ids [B, T], char ids [B, T, W]).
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
        Path(path).write_text(json.dumps(self.itos, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


class CharVocab:
    """Letter ids: 0 = pad, 1 = unknown letter. Built from training words only."""

    def __init__(self, itos: list[str]):
        self.itos = itos
        self.stoi = {c: i for i, c in enumerate(itos)}

    @classmethod
    def build(cls, token_lists, min_freq: int = 2) -> "CharVocab":
        counts = Counter(c for toks in token_lists for t in toks for c in t)
        chars = sorted((c for c, n in counts.items() if n >= min_freq), key=lambda c: (-counts[c], c))
        return cls([PAD, UNK] + chars)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, word: str, max_word_len: int = 20) -> list[int]:
        return [self.stoi.get(c, 1) for c in word[:max_word_len]] or [1]

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.itos, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CharVocab":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


class SentimentDataset(Dataset):
    def __init__(self, token_lists, labels, vocab: Vocab, label_names: list[str], max_len: int,
                 char_vocab: CharVocab | None = None, max_word_len: int = 20):
        token_lists = [list(t)[:max_len] or [UNK] for t in token_lists]
        self.ids = [vocab.encode(t, max_len) for t in token_lists]
        self.chars = ([[char_vocab.encode(w, max_word_len) for w in t] for t in token_lists]
                      if char_vocab is not None else None)
        index = {name: i for i, name in enumerate(label_names)}
        self.labels = [index[l] for l in labels]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i):
        if self.chars is None:
            return self.ids[i], self.labels[i]
        return self.ids[i], self.chars[i], self.labels[i]


def collate(batch, pad_id: int = 0):
    """Pad to the longest tweet in the batch.

    Word-only items -> (ids [B, T], lengths [B], labels [B]).
    Items with chars -> ((ids [B, T], chars [B, T, W]), lengths, labels), where W
    is the longest word in the batch; padding words and letters are id 0.
    """
    with_chars = len(batch[0]) == 3
    lengths = torch.tensor([len(item[0]) for item in batch], dtype=torch.long)
    T = int(lengths.max())
    ids = torch.full((len(batch), T), pad_id, dtype=torch.long)
    for row, item in enumerate(batch):
        ids[row, : len(item[0])] = torch.tensor(item[0], dtype=torch.long)
    labels = torch.tensor([item[-1] for item in batch], dtype=torch.long)
    if not with_chars:
        return ids, lengths, labels

    W = max(len(w) for item in batch for w in item[1])
    chars = torch.zeros((len(batch), T, W), dtype=torch.long)
    for row, item in enumerate(batch):
        for t, w in enumerate(item[1]):
            chars[row, t, : len(w)] = torch.tensor(w, dtype=torch.long)
    return (ids, chars), lengths, labels


def make_loaders(frames: dict, vocab: Vocab, label_names: list[str], max_len: int,
                 batch_size: int, seed: int, token_col: str = "tokens_clean",
                 char_vocab: CharVocab | None = None, max_word_len: int = 20) -> dict:
    """DataLoaders for every split. Only train is shuffled, with a seeded generator."""
    loaders = {}
    for split, df in frames.items():
        ds = SentimentDataset(df[token_col], df["label"], vocab, label_names, max_len,
                              char_vocab=char_vocab, max_word_len=max_word_len)
        g = torch.Generator().manual_seed(seed)
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=(split == "train"), generator=g,
            collate_fn=lambda b, p=vocab.pad_id: collate(b, p),
        )
    return loaders
