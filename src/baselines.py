"""TF-IDF baselines: Logistic Regression and Linear SVM.

Why these first: they train in seconds, are easy to interpret, and set the
score every neural model has to beat. If an LSTM cannot beat a well-tuned
TF-IDF model, the extra complexity is not paying for itself.

Two kinds of features, combined:
- word n-grams over the cleaned tokens ("bahut acchi", "<user>", "😂")
- character n-grams inside word boundaries ("bah", "ahu", "hut"), which give
  "bahut", "bohot" and "bhut" overlapping features: a cheap answer to the
  spelling-variation problem found in Part 1.
"""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


def split_ws(text: str) -> list[str]:
    """Whitespace tokenizer. text_clean is already tokenized, so keep tokens whole.

    A module-level function (not a lambda), so the fitted pipeline can be saved with joblib.
    """
    return text.split()


def build_features(kind: str = "word+char", word_ngrams=(1, 2), char_ngrams=(2, 5),
                   min_df: int = 2, sublinear_tf: bool = True):
    """kind: 'word', 'char' or 'word+char'."""
    word = TfidfVectorizer(
        tokenizer=split_ws, token_pattern=None, lowercase=False,
        ngram_range=tuple(word_ngrams), min_df=min_df, sublinear_tf=sublinear_tf,
    )
    char = TfidfVectorizer(
        analyzer="char_wb", lowercase=False,
        ngram_range=tuple(char_ngrams), min_df=min_df, sublinear_tf=sublinear_tf,
    )
    # Always a FeatureUnion, so feature names carry a "word__" or "char__" prefix.
    parts = {"word": [("word", word)], "char": [("char", char)], "word+char": [("word", word), ("char", char)]}
    if kind not in parts:
        raise ValueError(f"unknown feature kind: {kind}")
    return FeatureUnion(parts[kind])


def build_model(model: str = "logreg", C: float = 1.0, seed: int = 42, features: str = "word+char",
                bcfg: dict | None = None) -> Pipeline:
    """A full pipeline: TF-IDF features -> linear classifier."""
    b = bcfg or {}
    feats = build_features(
        features,
        word_ngrams=b.get("word_ngrams", (1, 2)),
        char_ngrams=b.get("char_ngrams", (2, 5)),
        min_df=b.get("min_df", 2),
        sublinear_tf=b.get("sublinear_tf", True),
    )
    if model == "logreg":
        clf = LogisticRegression(C=C, max_iter=3000, random_state=seed)
    elif model == "svm":
        clf = LinearSVC(C=C, max_iter=10000, random_state=seed)
    else:
        raise ValueError(f"unknown model: {model}")
    return Pipeline([("features", feats), ("clf", clf)])


def feature_names(pipe: Pipeline) -> list[str]:
    feats = pipe.named_steps["features"]
    return list(feats.get_feature_names_out())


def top_features(pipe: Pipeline, n: int = 15) -> dict[str, list[tuple[str, float]]]:
    """Highest-weighted features per class for a fitted linear model."""
    clf = pipe.named_steps["clf"]
    names = feature_names(pipe)
    out = {}
    for i, label in enumerate(clf.classes_):
        w = clf.coef_[i]
        top = w.argsort()[::-1][:n]
        out[label] = [(names[j], float(w[j])) for j in top]
    return out
