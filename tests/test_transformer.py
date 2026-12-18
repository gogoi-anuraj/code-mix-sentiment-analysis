"""Tests for the transformer fine-tuning loop and calibration, using a tiny random BERT.

MuRIL itself is downloaded on Kaggle. Here a 2-layer BERT with a small word-level
vocabulary stands in, so the loop, batching and saving can be checked in seconds.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibration import ece, fit_temperature, logits_from_probs, nll, reliability, softmax  # noqa: E402
from src.transformer import make_text_loaders, predict_logits, tokenizer_stats, train_transformer  # noqa: E402

LABELS = ["negative", "neutral", "positive"]
WORDS = ["bahut", "accha", "love", "bakwas", "bekar", "hate", "kal", "office", "news", "yaar", "movie", "hai"]


def tiny_bert(tmp_path):
    """A 2-layer BERT and a whole-word tokenizer (built directly, so it works on any transformers version)."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS
    tk = Tokenizer(models.WordPiece(vocab={w: i for i, w in enumerate(vocab)}, unk_token="[UNK]"))
    tk.normalizer = normalizers.Lowercase()
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]",
                                                      special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]",
                                  cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
    assert tok.unk_token_id not in tok(WORDS[0])["input_ids"]     # the words really are in the vocabulary
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=64, max_position_embeddings=64, num_labels=3)
    torch.manual_seed(0)
    return tok, BertForSequenceClassification(cfg)


def toy_frames():
    rows = [("bahut accha movie", "positive"), ("love it yaar", "positive"), ("bakwas movie hai", "negative"),
            ("bekar hate", "negative"), ("kal office hai", "neutral"), ("news hai yaar", "neutral")]
    df = pd.DataFrame(rows * 12, columns=["text", "label"])
    return {"train": df, "val": df.iloc[:18], "test": df.iloc[:18]}


def test_loaders_pad_dynamically(tmp_path):
    tok, _ = tiny_bert(tmp_path)
    loaders = make_text_loaders(toy_frames(), "text", tok, LABELS, max_len=16, batch_size=4, seed=0)
    batch = next(iter(loaders["train"]))
    assert set(batch) == {"input_ids", "attention_mask", "labels"}
    assert batch["input_ids"].shape[1] <= 6                      # [CLS] + up to 3 words + [SEP], padded per batch


def test_fine_tuning_learns_and_restores_best_epoch(tmp_path):
    tok, model = tiny_bert(tmp_path)
    loaders = make_text_loaders(toy_frames(), "text", tok, LABELS, max_len=16, batch_size=8, seed=0)
    model, hist = train_transformer(model, loaders, torch.device("cpu"), epochs=15, lr=1e-3, warmup_ratio=0.1,
                                    fp16=True, patience=15, verbose=False)   # fp16 is ignored on CPU
    best = max(h["val_macro_f1"] for h in hist)
    logits, _ = predict_logits(model, loaders["val"], torch.device("cpu"))
    from sklearn.metrics import f1_score
    restored = f1_score(loaders["val"].dataset.labels, logits.argmax(1), average="macro")
    assert best > 0.9 and restored == pytest.approx(best)


def test_save_and_reload(tmp_path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok, model = tiny_bert(tmp_path)
    model.save_pretrained(tmp_path / "m")
    tok.save_pretrained(tmp_path / "m")
    again = AutoModelForSequenceClassification.from_pretrained(tmp_path / "m").eval()
    tok2 = AutoTokenizer.from_pretrained(tmp_path / "m")
    x = tok2(["bahut accha"], return_tensors="pt")
    with torch.no_grad():
        assert torch.allclose(again(**x).logits, model.eval()(**x).logits, atol=1e-5)


def test_tokenizer_stats(tmp_path):
    tok, _ = tiny_bert(tmp_path)
    s = tokenizer_stats(tok, ["bahut accha love", "zzz"], max_len=4)   # 5 and 3 tokens with [CLS]/[SEP]
    assert s["max"] == 5 and s["share_over_max_len"] == 0.5
    assert s["unk_rate"] == pytest.approx(1 / 8)                     # "zzz" is the only unknown of 8 tokens


def test_calibration_tools():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 2000)
    true_logits = rng.normal(size=(2000, 3))
    true_logits[np.arange(2000), y] += 1.5
    over = true_logits * 3                                      # an overconfident model: same ranking, sharper
    t = fit_temperature(over, y)
    assert 2.0 < t < 4.5                                         # recovers roughly the factor of 3
    assert ece(softmax(over, t), y) < ece(softmax(over), y)
    assert nll(softmax(over, t), y) < nll(softmax(over), y)
    assert (softmax(over, t).argmax(1) == softmax(over).argmax(1)).all()   # predictions unchanged
    assert all(0 <= c <= 1 and 0 <= a <= 1 for c, a, _ in reliability(softmax(over), y))
    p = softmax(true_logits)
    assert np.allclose(softmax(logits_from_probs(p)), p)
