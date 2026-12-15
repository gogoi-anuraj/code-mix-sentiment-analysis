import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines import build_model, top_features  # noqa: E402
from src.evaluate import compute_metrics, log_result, save_predictions  # noqa: E402

LABELS = ["negative", "neutral", "positive"]


def test_metrics_match_hand_calculation():
    y_true = ["positive", "positive", "negative", "neutral"]
    y_pred = ["positive", "negative", "negative", "neutral"]
    m = compute_metrics(y_true, y_pred, LABELS)
    assert m["accuracy"] == pytest.approx(0.75)
    # negative: P=1/2 R=1 F1=2/3; neutral: 1; positive: P=1 R=1/2 F1=2/3
    assert m["f1_negative"] == pytest.approx(2 / 3)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 1 + 2 / 3) / 3)


def test_missing_class_gives_zero_not_error():
    m = compute_metrics(["positive", "negative"], ["positive", "positive"], LABELS)
    assert m["f1_neutral"] == 0.0


def _cfg(tmp_path):
    return {"paths": {"results_log": tmp_path / "log.csv", "predictions_dir": tmp_path / "pred"}}


def test_results_log_appends(tmp_path):
    cfg = _cfg(tmp_path)
    m = compute_metrics(["positive"], ["positive"], LABELS)
    log_result(cfg, run_id="a", part="3", model="x", split="val", metrics=m)
    log = log_result(cfg, run_id="b", part="3", model="y", split="test", metrics=m, params={"C": 1})
    assert list(log["run_id"]) == ["a", "b"]
    assert pd.read_csv(cfg["paths"]["results_log"]).shape[0] == 2


def test_predictions_saved_with_probabilities(tmp_path):
    cfg = _cfg(tmp_path)
    df = pd.DataFrame({"id": ["1", "2"], "label": ["positive", "negative"]})
    proba = np.array([[0.1, 0.2, 0.7], [0.6, 0.3, 0.1]])
    path = save_predictions(cfg, "run", "val", df, ["positive", "negative"], LABELS, proba=proba)
    out = pd.read_csv(path)
    assert list(out.columns) == ["id", "label", "pred", "prob_negative", "prob_neutral", "prob_positive"]


TOY = pd.DataFrame({
    "text_clean": ["bahut accha movie 😍", "bohot acchi film ❤", "bekar movie 😡", "bakwas film yaar 😡",
                   "kal office jana hai", "aaj ghar pe hoon"] * 5,
    "label": ["positive", "positive", "negative", "negative", "neutral", "neutral"] * 5,
})


@pytest.mark.parametrize("model", ["logreg", "svm"])
@pytest.mark.parametrize("features", ["word", "char", "word+char"])
def test_pipelines_fit_and_predict(model, features):
    pipe = build_model(model, C=1.0, features=features, bcfg={"min_df": 1})
    pipe.fit(TOY["text_clean"], TOY["label"])
    pred = pipe.predict(["bahut accha film"])
    assert pred[0] in LABELS


def test_char_features_link_spelling_variants():
    """'bhut' never appears in training, but char n-grams still score it."""
    pipe = build_model("logreg", C=10, features="char", bcfg={"min_df": 1})
    pipe.fit(TOY["text_clean"], TOY["label"])
    assert pipe.predict(["bhut acchaa"])[0] == "positive"


def test_top_features_per_class():
    pipe = build_model("logreg", features="word", bcfg={"min_df": 1}).fit(TOY["text_clean"], TOY["label"])
    top = top_features(pipe, n=3)
    assert set(top) == set(LABELS)
    assert "word__😡" in [w for w, _ in top["negative"]]
