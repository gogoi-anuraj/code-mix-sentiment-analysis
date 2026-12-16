"""Tests for the vocabulary, batching, the three LSTM variants, training and new metrics."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import Vocab, collate, make_loaders  # noqa: E402
from src.evaluate import bootstrap_ci, compute_metrics, evaluate_split, similarity_to_train  # noqa: E402
from src.models import LSTMClassifier, VARIANTS  # noqa: E402
from src.train import predict, train_model  # noqa: E402

LABELS = ["negative", "neutral", "positive"]


def test_vocab_reserves_pad_and_unk_and_respects_min_freq():
    v = Vocab.build([["yaar", "bahut", "yaar"], ["yaar", "rare"]], min_freq=2)
    assert v.itos[:3] == ["<pad>", "<unk>", "yaar"]
    assert v.encode(["yaar", "rare", "never"]) == [2, 1, 1]
    assert v.encode([], max_len=5) == [1]                       # never empty
    assert v.encode(["yaar"] * 10, max_len=4) == [2] * 4


def test_vocab_round_trip(tmp_path):
    v = Vocab.build([["a", "a", "b", "b"]], min_freq=1)
    v.save(tmp_path / "v.json")
    assert Vocab.load(tmp_path / "v.json").itos == v.itos


def test_collate_pads_to_longest_in_batch():
    ids, lengths, y = collate([([5, 6, 7], 0), ([8], 2)])
    assert ids.tolist() == [[5, 6, 7], [8, 0, 0]]
    assert lengths.tolist() == [3, 1] and y.tolist() == [0, 2]


WORD_VARIANTS = [v for v, spec in VARIANTS.items() if not spec["chars"]]


@pytest.mark.parametrize("variant", WORD_VARIANTS)
def test_forward_shapes(variant):
    torch.manual_seed(0)
    m = LSTMClassifier(50, variant=variant, embed_dim=16, hidden_dim=8)
    ids, lengths, _ = collate([([5, 6, 7, 8], 0), ([9, 4], 1)])
    logits, w = m(ids, lengths, return_attention=True)
    assert logits.shape == (2, 3)
    if variant == "bilstm_attn":
        assert w.shape == (2, 4)
        assert torch.allclose(w.sum(1), torch.ones(2))
        assert torch.all(w[1, 2:] == 0)                          # no attention on padding
    else:
        assert w is None


def test_padding_does_not_change_the_prediction():
    """Packing means extra padding must not change a tweet's output."""
    torch.manual_seed(0)
    for variant in WORD_VARIANTS:
        m = LSTMClassifier(50, variant=variant, embed_dim=16, hidden_dim=8).eval()
        short = m(torch.tensor([[5, 6]]), torch.tensor([2]))
        padded = m(torch.tensor([[5, 6, 0, 0, 0]]), torch.tensor([2]))
        assert torch.allclose(short, padded, atol=1e-6), variant


def _toy_frames():
    pos = [["bahut", "accha", "😍"], ["love", "it", "yaar"], ["shandaar", "movie"]]
    neg = [["bakwas", "movie", "😡"], ["bekar", "yaar"], ["worst", "film", "ever"]]
    neu = [["kal", "office", "jana"], ["aaj", "ghar", "pe"], ["news", "dekho"]]
    rows = [(t, "positive") for t in pos] + [(t, "negative") for t in neg] + [(t, "neutral") for t in neu]
    df = pd.DataFrame(rows * 8, columns=["tokens_clean", "label"])
    return {"train": df, "val": df.iloc[:18], "test": df.iloc[:18]}


def test_training_learns_a_toy_task():
    torch.manual_seed(0)
    frames = _toy_frames()
    vocab = Vocab.build(frames["train"]["tokens_clean"], min_freq=1)
    loaders = make_loaders(frames, vocab, LABELS, max_len=8, batch_size=8, seed=0)
    model = LSTMClassifier(len(vocab), variant="bilstm_attn", embed_dim=16, hidden_dim=16, dropout=0.1)
    model, hist = train_model(model, loaders, "cpu", epochs=25, lr=1e-2, patience=25, verbose=False)
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]
    out = predict(model, loaders["val"], "cpu", return_attention=True)
    acc = (out["proba"].argmax(1) == np.array([LABELS.index(l) for l in frames["val"]["label"]])).mean()
    assert acc > 0.9
    assert len(out["attention"]) == 18


def test_bootstrap_interval_contains_the_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.choice(LABELS, 300)
    p = np.where(rng.random(300) < 0.7, y, rng.choice(LABELS, 300))
    lo, hi = bootstrap_ci(y, p, LABELS, n_samples=200)
    point = compute_metrics(y, p, LABELS)["macro_f1"]
    assert lo < point < hi and hi - lo < 0.2


def test_near_duplicates_are_found_and_excluded():
    train = ["happy birthday bhai bahut pyaar", "kal office jana hai yaar", "movie bakwas thi"]
    texts = ["happy birthday bhai bahut pyaar", "aaj match dekhenge sab log"]
    sims = similarity_to_train(train * 2, texts)
    assert sims[0] > 0.99 and sims[1] < 0.5
    m = evaluate_split(["positive", "neutral"], ["positive", "negative"], LABELS,
                       novel_mask=sims < 0.8, n_boot=50)
    assert m["n_novel"] == 1 and "macro_f1_ci_low" in m


# ----------------------------------------------------------------- Part 4b ----

from src.dataset import CharVocab  # noqa: E402


def test_char_vocab_and_char_batches():
    cv = CharVocab.build([["bahut", "bhut"], ["yaar"]], min_freq=1)
    assert cv.itos[:2] == ["<pad>", "<unk>"]
    assert cv.encode("bhut") == [cv.stoi[c] for c in "bhut"]
    assert cv.encode("bahutttttt", max_word_len=4) == [cv.stoi[c] for c in "bahu"]
    (ids, chars), lengths, y = collate([([5, 6], [[3, 4, 5], [6]], 0), ([7], [[3, 4]], 2)])
    assert ids.shape == (2, 2) and chars.shape == (2, 2, 3)
    assert chars[0, 1].tolist() == [6, 0, 0] and chars[1, 1].tolist() == [0, 0, 0]


def _char_model(**kw):
    return LSTMClassifier(50, variant="char_bilstm_attn", embed_dim=16, hidden_dim=8, n_chars=20,
                          char_dim=8, char_filters=12, **kw)


def test_char_model_shapes_and_padding_invariance():
    torch.manual_seed(0)
    m = _char_model().eval()
    ids = torch.tensor([[5, 6]])
    chars = torch.tensor([[[3, 4, 5], [6, 7, 0]]])
    a = m((ids, chars), torch.tensor([2]))
    # extra padding words AND extra padding letters must not change the output
    ids_p = torch.tensor([[5, 6, 0, 0]])
    chars_p = torch.zeros((1, 4, 6), dtype=torch.long)
    chars_p[0, 0, :3] = torch.tensor([3, 4, 5]); chars_p[0, 1, :2] = torch.tensor([6, 7])
    b = m((ids_p, chars_p), torch.tensor([2]))
    assert a.shape == (1, 3) and torch.allclose(a, b, atol=1e-6)


def test_unknown_words_still_differ_by_spelling():
    """Two words that are both <unk> give different outputs when their letters differ."""
    torch.manual_seed(0)
    m = _char_model().eval()
    unk = torch.tensor([[1]])
    a = m((unk, torch.tensor([[[3, 4, 5]]])), torch.tensor([1]))
    b = m((unk, torch.tensor([[[9, 10, 11]]])), torch.tensor([1]))
    assert not torch.allclose(a, b)


def test_word_dropout_only_in_training():
    torch.manual_seed(0)
    m = LSTMClassifier(50, variant="bilstm", embed_dim=16, hidden_dim=8, word_dropout=0.9, dropout=0.0)
    ids, lengths = torch.tensor([[5, 6, 7, 8]]), torch.tensor([4])
    m.eval()
    assert torch.allclose(m(ids, lengths), m(ids, lengths))            # deterministic at eval
    m.train()
    outs = {tuple(m(ids, lengths).detach().round(decimals=5).flatten().tolist()) for _ in range(5)}
    assert len(outs) > 1                                               # random at train


def test_char_model_trains_on_toy_task():
    torch.manual_seed(0)
    frames = _toy_frames()
    vocab = Vocab.build(frames["train"]["tokens_clean"], min_freq=1)
    cv = CharVocab.build(frames["train"]["tokens_clean"], min_freq=1)
    loaders = make_loaders(frames, vocab, LABELS, max_len=8, batch_size=8, seed=0, char_vocab=cv)
    model = LSTMClassifier(len(vocab), variant="char_bilstm_attn", embed_dim=16, hidden_dim=16,
                           dropout=0.1, n_chars=len(cv), char_dim=8, char_filters=16, word_dropout=0.1)
    model, hist = train_model(model, loaders, "cpu", epochs=25, lr=1e-2, patience=25, verbose=False)
    out = predict(model, loaders["val"], "cpu", return_attention=True)
    acc = (out["proba"].argmax(1) == np.array([LABELS.index(l) for l in frames["val"]["label"]])).mean()
    assert acc > 0.9 and len(out["attention"]) == 18
