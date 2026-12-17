"""Tests for the token taggers, their metrics and the save/load wrapper."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import CharVocab, Vocab  # noqa: E402
from src.evaluate import align_to  # noqa: E402
from src.tagger import (CharNgramTagger, RuleDictTagger, Tagger, build_tagger, collate_tags,  # noqa: E402
                        is_symbolic, make_tag_loaders, predict_tag_ids, tag_metrics, train_tagger)

TAGS = ["Hin", "Eng", "O"]
TCFG = {"word_embed_dim": 16, "char_embed_dim": 8, "char_filters": 12, "char_kernel": 3, "hidden_dim": 16,
        "dropout": 0.1, "word_dropout": 0.0, "max_word_len": 20}


def _toy():
    sents = [
        (["<user>", "yaar", "movie", "bahut", "acchi", "thi", "😍"], ["O", "Hin", "Eng", "Hin", "Hin", "Hin", "O"]),
        (["kal", "office", "jana", "hai", "!"], ["Hin", "Eng", "Hin", "Hin", "O"]),
        (["this", "is", "so", "good", "yaar"], ["Eng", "Eng", "Eng", "Eng", "Hin"]),
        (["kya", "scene", "hai", "bhai", "<url>"], ["Hin", "Eng", "Hin", "Hin", "O"]),
    ]
    df = pd.DataFrame(sents * 10, columns=["tokens_clean", "tags_clean"])
    return {"train": df, "val": df.iloc[:8]}


def test_symbolic_tokens():
    assert all(is_symbolic(t) for t in ["<user>", "!", "😍", "123", "..", "<url>"])
    assert not any(is_symbolic(t) for t in ["yaar", "यार", "2day"])


def test_rule_dict_tagger():
    data = _toy()["train"]
    t = RuleDictTagger().fit(data["tokens_clean"], data["tags_clean"])
    assert t.tag(["yaar", "office", "!", "यार", "😂", "unseenword"]) == ["Hin", "Eng", "O", "Hin", "O", "Hin"]


def test_char_ngram_tagger_handles_unseen_spellings():
    data = _toy()["train"]
    t = CharNgramTagger(C=10).fit(data["tokens_clean"], data["tags_clean"])
    assert t.tag(["!", "यार"]) == ["O", "Hin"]
    assert t.tag(["yaaar"])[0] == "Hin"                       # unseen, but looks like "yaar"


def test_collate_pads_tags_with_ignore():
    (ids, chars), lengths, tags = collate_tags([([5, 6], [[3, 4], [5]], [0, 1]), ([7], [[6]], [2])])
    assert tags.tolist() == [[0, 1], [2, -100]] and chars.shape == (2, 2, 2)


def test_neural_tagger_learns_toy_task_and_round_trips(tmp_path):
    torch.manual_seed(0)
    data = _toy()
    vocab = Vocab.build(data["train"]["tokens_clean"], min_freq=1)
    cv = CharVocab.build(data["train"]["tokens_clean"], min_freq=1)
    loaders = make_tag_loaders(data, vocab, cv, TAGS, batch_size=8, seed=0)
    model = build_tagger(len(vocab), len(cv), TCFG, 3, vocab)
    model, hist = train_tagger(model, loaders, "cpu", epochs=30, lr=1e-2, patience=30, verbose=False)
    assert hist[-1]["val_macro_f1"] > 0.95

    tagger = Tagger(model, vocab, cv, TAGS)
    assert tagger.tag(["kal", "office", "jana", "hai"]) == ["Hin", "Eng", "Hin", "Hin"]
    assert tagger.tag_batch([[], ["yaar"]])[0] == []
    tagger.save(tmp_path, TCFG)
    again = Tagger.load(tmp_path)
    assert again.tag(["kal", "office", "jana", "hai"]) == tagger.tag(["kal", "office", "jana", "hai"])


def test_tag_metrics_subsets_and_error_rates():
    toks = [["yaar", "office", "!", "kal"]]
    gold = [["Hin", "Eng", "O", "Hin"]]
    pred = [["Hin", "Hin", "O", "Eng"]]
    m = tag_metrics(gold, pred, toks, train_words={"yaar", "office"})
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["latin_words"] == 3 and m["latin_accuracy"] == pytest.approx(1 / 3)
    assert m["eng_as_hin"] == 1.0 and m["hin_as_eng"] == pytest.approx(0.5)
    assert m["unseen_latin_words"] == 1 and m["unseen_accuracy"] == 0.0


def test_align_to_raises_on_mismatched_ids():
    df = pd.DataFrame({"id": ["1", "2", "3"]})
    assert align_to(pd.DataFrame({"id": ["3", "1"]}), df).tolist() == [2, 0]
    with pytest.raises(ValueError):
        align_to(pd.DataFrame({"id": ["1", "99"]}), df)
