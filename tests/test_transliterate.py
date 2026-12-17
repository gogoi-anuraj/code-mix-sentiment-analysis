"""Tests for re-ranking, span transliteration and the evaluation helpers.

The real IndicXlit model is downloaded on Kaggle; here a fake engine stands in.
It reproduces the Part 0 problem: the right answer is a candidate, but a wrong
one is ranked first.
"""

import json
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.transliterate import (HindiFrequency, SpanTransliterator, edit_distance,  # noqa: E402
                               load_aksharantar_pairs, normalize_frames, rerank, score_transliteration,
                               should_transliterate)


class FakeEngine:
    TABLE = {
        "kal": (["काल", "कल", "कॉल"], [-0.20, -0.30, -1.0]),
        "dost": (["डोस्ट", "दोस्त"], [-0.10, -0.40]),
        "yaar": (["यार"], [-0.05]),
        "bahut": (["बहुत"], [-0.05]),
        "bohot": (["बहोत", "बहुत"], [-0.10, -0.20]),
        # real Part 6 outputs: right answer deep in the list, or absent
        "ki": (["ईकेआई", "इकेआई", "इकी", "इकि", "इकेआइ", "ईकेआइ", "कीआई", "की"],
               [-0.33, -0.44, -0.60, -0.65, -0.78, -0.78, -0.84, -0.88]),
        "sir": (["इसिर", "ईसिर", "इसीर"], [-0.29, -0.46, -0.52]),
    }

    def __init__(self):
        self.calls = 0

    def translit_scored(self, words, topk=1):
        self.calls += 1
        return [tuple(x[:topk] for x in self.TABLE.get(w, ([w + "?"], [0.0]))) for w in words]


FREQ = {"कल": 5.6, "काल": 5.3, "दोस्त": 5.2, "बहुत": 6.3, "यार": 5.5, "की": 7.4}.get


def freq(word):
    return FREQ(word, 0.0)


def test_should_transliterate_rules():
    assert should_transliterate("yaar", "Hin")
    assert not should_transliterate("yaar", "Eng")             # English-tagged words stay
    assert not should_transliterate("k", "Hin")                # too short
    assert not should_transliterate("bjp", "Hin")              # no vowel: acronym
    assert not should_transliterate("<user>", "O")
    assert not should_transliterate("यार", "Hin")              # already Devanagari
    assert should_transliterate("bjp", "Hin", skip_no_vowel=False)


def test_rerank_prefers_frequent_real_words():
    assert rerank(["काल", "कल"], [-0.2, -0.3], freq, lam=0.0) == ["काल", "कल"]   # model order
    assert rerank(["काल", "कल"], [-0.2, -0.3], freq, lam=1.0)[0] == "कल"
    assert rerank(["डोस्ट", "दोस्त"], [-0.1, -0.4], freq, lam=0.5)[0] == "दोस्त"  # unseen word loses


def test_span_transliterator_changes_only_hindi_words_and_caches():
    eng = FakeEngine()
    span = SpanTransliterator(eng, freq=freq, lam=1.0, topk=3)
    toks = ["<user>", "kal", "office", "dost", "bjp", "😂", "yaar"]
    tags = ["O", "Hin", "Eng", "Hin", "Hin", "O", "Hin"]
    assert span.normalize(toks, tags) == ["<user>", "कल", "office", "दोस्त", "bjp", "😂", "यार"]
    calls = eng.calls
    span.normalize(toks, tags)
    assert eng.calls == calls                                  # second time: all from cache


def test_spelling_variants_collapse():
    span = SpanTransliterator(FakeEngine(), freq=freq, lam=1.0, topk=3)
    assert span.normalize(["bahut"], ["Hin"]) == span.normalize(["bohot"], ["Hin"]) == ["बहुत"]


def test_normalize_frames_adds_columns_per_tag_source():
    df = pd.DataFrame({"tokens_clean": [["kal", "office"]], "tags_clean": [["Hin", "Eng"]]})
    span = SpanTransliterator(FakeEngine(), freq=freq, lam=1.0, topk=3)
    out = normalize_frames({"val": df}, span, {"gold": {"val": df["tags_clean"]},
                                              "pred": {"val": [["Eng", "Eng"]]}})
    row = out["val"].iloc[0]
    assert row["tokens_norm_gold"] == ["कल", "office"] and row["tokens_norm_pred"] == ["kal", "office"]
    assert row["text_norm_gold"] == "कल office"


@pytest.mark.parametrize("as_lines", [True, False])
def test_aksharantar_loader_reads_both_formats(tmp_path, as_lines):
    rows = [{"english word": "kal", "native word": "कल"}, {"english word": "kal", "native word": "काल"},
            {"english word": "dost", "native word": "दोस्त"}, {"english word": "x-1", "native word": "?"}]
    body = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) if as_lines else json.dumps(rows, ensure_ascii=False)
    zp = tmp_path / "hin.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("hin/hin_test.json", body)
        z.writestr("hin/hin_train.json", "[]")
    pairs = load_aksharantar_pairs(zp, "test")
    assert pairs == {"kal": {"कल", "काल"}, "dost": {"दोस्त"}}


def test_scores_and_edit_distance():
    assert edit_distance("कल", "काल") == 1 and edit_distance("abc", "abc") == 0
    pairs = {"kal": {"कल"}, "dost": {"दोस्त"}}
    m = score_transliteration(pairs, {"kal": ["काल", "कल"], "dost": ["दोस्त"]}, k=2)
    assert m["top1"] == 0.5 and m["top2"] == 1.0 and 0 < m["cer"] < 0.2


def test_real_hindi_frequencies():
    f = HindiFrequency("hi")
    assert f("कल") > f("काल") > 0 and f("डोस्ट") == 0


def test_short_words_use_deep_candidates_or_stay_roman():
    span = SpanTransliterator(FakeEngine(), freq=freq, lam=0.25, topk=10)
    # की is 8th with the model, but its frequency lifts it to first
    assert span.normalize(["ki"], ["Hin"]) == ["की"]
    # no known Hindi word among the candidates: keep the Roman word
    assert span.normalize(["sir"], ["Hin"]) == ["sir"] and "sir" in span.kept_short
    # with only 5 candidates की is never seen, and the rule keeps "ki" in Roman instead of ईकेआई
    assert SpanTransliterator(FakeEngine(), freq=freq, lam=0.25, topk=5).normalize(["ki"], ["Hin"]) == ["ki"]
    # the rule can be switched off
    off = SpanTransliterator(FakeEngine(), freq=freq, lam=0.25, topk=5, short_needs_known=False)
    assert off.normalize(["ki"], ["Hin"]) == ["ईकेआई"]
