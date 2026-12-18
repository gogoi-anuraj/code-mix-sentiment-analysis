"""Tests for the app pipeline (src/pipeline.py) on a tiny synthetic bundle."""

import numpy as np
import pytest

from app_fixtures import FakeEngine, make_bundle, to_deva

from src.calibration import low_confidence_threshold
from src.pipeline import BhashaMix, load_lstm


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    cfg, bundle, muril = make_bundle(tmp_path_factory.mktemp("bundle"))
    return BhashaMix(cfg, bundle, muril=muril, transliterator=FakeEngine())


def test_analyze_returns_everything_the_app_shows(app):
    r = app.analyze("@raj Movie ekdum bakwas thi yaar 😤 worst!", model="muril")
    assert r["tokens"][0] == "<user>" and "bakwas" in r["tokens"]
    assert len(r["tags"]) == len(r["tokens"]) == len(r["norm"])
    assert to_deva("bakwas") in r["norm"] and "worst" in r["norm"]            # only Hindi words converted
    assert abs(sum(r["proba"].values()) - 1) < 1e-5 and r["label"] in r["proba"]
    assert 0 <= r["cmi"] <= 50 and r["style"]
    assert r["attention"] is not None and len(r["attention"]) == len(r["attention_tokens"])
    assert abs(sum(r["attention"]) - 1) < 1e-4
    assert {a["model"] for a in r["agreement"]} == {"MuRIL", "TF-IDF + LogReg", "Char BiLSTM + attention"}
    assert sum(a["chosen"] for a in r["agreement"]) == 1
    assert set(r["timings"]) >= {"cleaning + word tags", "transliteration"} and r["total_ms"] > 0


def test_every_model_and_approach_runs(app):
    for model, approaches in app.available().items():
        for ap in approaches:
            r = app.analyze("bahut badhiya movie hai, love it", model=model, approach=ap)
            assert r["model"] == model and r["approach"] == ap
    assert app.analyze("accha", model="muril", approach="C")["approach"] == "A"   # MuRIL has no C: falls back


def test_trained_models_get_the_toy_task_right(app):
    assert app.analyze("bakwas ghatiya hate worst", model="tfidf")["label"] == "negative"
    assert app.analyze("accha badhiya love great", model="char_lstm")["label"] == "positive"


def test_devanagari_input_is_hindi_and_empty_input_is_an_error(app):
    r = app.analyze("बहुत अच्छा", model="tfidf")
    assert r["tags"] == ["Hin", "Hin"] and r["style"] == "Hindi in Devanagari"
    assert "error" in app.analyze("   ", model="tfidf")


def test_predict_batch_keeps_rows_and_handles_empty(app):
    df = app.predict_batch(["accha badhiya love", "", None, "bakwas worst"], model="char_lstm", approach="C")
    assert len(df) == 4 and df["prediction"].isna().sum() == 2
    assert df.loc[0, "prediction"] == "positive" and df.loc[3, "prediction"] == "negative"
    assert {"writing_style", "cmi", "hindi_words"} <= set(df.columns)
    probs = df[["prob_negative", "prob_neutral", "prob_positive"]].dropna().values
    assert np.allclose(probs.sum(1), 1, atol=1e-3)


def test_saved_lstm_reloads_identically(app, tmp_path):
    fit = app.lstm["A"]
    again = load_lstm(app.bundle / "char_lstm_A")
    from src.pipeline import lstm_run
    toks = [["accha", "movie"], ["bakwas", "hai", "yaar"]]
    a = lstm_run(fit, toks, 32, 20, app.labels)
    b = lstm_run(again, toks, 32, 20, app.labels)
    assert np.allclose(a, b)


def test_low_confidence_threshold():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.34, 1.0, 2000)
    y = np.zeros(2000, dtype=int)
    correct = rng.uniform(size=2000) < conf          # accuracy grows with confidence
    probs = np.zeros((2000, 3))
    for i, (c, ok) in enumerate(zip(conf, correct)):
        k = 0 if ok else 1
        probs[i, k] = c
        probs[i, [j for j in range(3) if j != k]] = (1 - c) / 2
    # accuracy below t is about (0.34 + t) / 2: under 0.6 until t ≈ 0.86, under 0.5 until t ≈ 0.66
    t60 = low_confidence_threshold(probs, y, min_accuracy=0.6)
    assert 0.75 <= t60 <= 0.9
    t = low_confidence_threshold(probs, y)
    assert 0.55 <= t <= 0.7
    below = probs.max(1) < t
    assert (probs[below].argmax(1) == 0).mean() < 0.5


def test_build_space_folder(tmp_path):
    from pathlib import Path

    from src.deploy import build_space, space_requirements

    root = Path(__file__).resolve().parents[1]
    results = tmp_path / "results"
    (results / "figures").mkdir(parents=True)
    (results / "figures" / "part8b_robustness.png").write_bytes(b"png")
    versions = {"python": "3.12", "torch": "2.9.0", "transformers": "5.1.0", "scikit-learn": "1.8.0"}
    out = build_space(tmp_path / "space", root, versions, results, "me", "repo")
    assert (out / "app" / "app.py").exists() and (out / "src" / "pipeline.py").exists()
    assert (out / "configs" / "config.yaml").exists() and (out / "results" / "figures" / "part8b_robustness.png").exists()
    docker = (out / "Dockerfile").read_text()
    assert "FROM python:3.12-slim" in docker and "torch==2.9.0" in docker and "{" not in docker.split("CMD")[0]
    readme = (out / "README.md").read_text()
    assert "sdk: docker" in readme and "app_port: 8501" in readme and "github.com/me/repo" in readme
    req = space_requirements(versions)
    assert "scikit-learn==1.8.0" in req and "transformers==5.1.0" in req and "torch" not in req
    assert not list(out.rglob("__pycache__"))


def test_app_still_works_if_transliterator_fails(tmp_path, monkeypatch):
    import src.transliterate as TL
    from app_fixtures import make_bundle

    cfg, bundle, muril = make_bundle(tmp_path, epochs=1)

    def broken(cfg):
        raise OSError("no internet")

    monkeypatch.setattr(TL, "load_transliterator", broken)
    app = BhashaMix(cfg, bundle, muril=muril)
    r = app.analyze("bahut accha movie", model="tfidf")
    assert app.translit_error.startswith("OSError") and r["norm"] == r["tokens"]


def test_muril_in_bfloat16_gives_nearly_the_same_probabilities(tmp_path):
    import torch
    from app_fixtures import FakeEngine, make_bundle

    from src.pipeline import load_muril

    cfg, bundle, (tok, model) = make_bundle(tmp_path, epochs=1)
    model.save_pretrained(tmp_path / "muril")
    tok.save_pretrained(tmp_path / "muril")
    full = BhashaMix(cfg, bundle, muril=load_muril(tmp_path / "muril"), transliterator=FakeEngine())
    half = BhashaMix(cfg, bundle, muril=load_muril(tmp_path / "muril", dtype="bfloat16"), transliterator=FakeEngine())
    assert next(half.muril.parameters()).dtype == torch.bfloat16
    a = full.analyze("accha badhiya movie", model="muril")["proba"]
    b = half.analyze("accha badhiya movie", model="muril")["proba"]
    assert all(abs(a[k] - b[k]) < 0.02 for k in a)
