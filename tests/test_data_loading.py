"""Tests for the SentiMix loader and code-mixing measures, on small synthetic files
that mimic the release layout (no download needed)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.codemix import code_mixing_index, writing_style  # noqa: E402
from src.data_loading import load_sentimix, parse_conll  # noqa: E402

LABELS = ["positive", "negative", "neutral"]


def _tweet(i, label, words):
    meta = f"meta\t{i}\t{label}" if label else f"meta\t{i}"
    return "\n".join([meta] + [f"{w}\t{t}" for w, t in words]) + "\n\n"


def _make_release(root: Path, n_train=60, n_dev=15, n_test=15, test_labels_inline=False):
    words = [("yaar", "Hin"), ("movie", "Eng"), ("bahut", "Hin"), ("acchi", "Hin"), ("!", "O")]
    root.mkdir(parents=True)

    def write(name, start, n, labelled):
        body = "".join(
            _tweet(start + i, LABELS[i % 3] if labelled else None, words + [(f"w{start + i}", "Eng")])
            for i in range(n)
        )
        (root / name).write_text(body, encoding="utf-8")

    write("train_14k_split_conll.txt", 0, n_train, True)
    write("dev_3k_split_conll.txt", 1000, n_dev, True)
    write("Hindi_test_unalbelled_conll_updated.txt", 2000, n_test, test_labels_inline)
    if not test_labels_inline:
        lines = ["Uid,Sentiment"] + [f"{2000 + i},{LABELS[i % 3]}" for i in range(max(n_test, 100))]
        (root / "test_labels_hinglish.txt").write_text("\n".join(lines))
    # A Spanglish file that must be ignored
    (root / "spanglish_train.conll").write_text(_tweet(9, "positive", [("hola", "spa"), ("bro", "Eng")]))


def test_parse_conll_reads_tokens_tags_and_labels(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text(_tweet(1, "positive", [("@", "O"), ("yaar", "Hin"), ("nice", "Eng")]) + _tweet(2, None, [("ok", "Eng")]))
    tweets = parse_conll(p)
    assert [t["id"] for t in tweets] == ["1", "2"]
    assert tweets[0]["tags"] == ["O", "Hin", "Eng"]
    assert tweets[0]["text"] == "@ yaar nice"
    assert tweets[0]["label"] == "positive" and tweets[1]["label"] is None


def test_load_sentimix_joins_test_labels_and_skips_spanglish(tmp_path):
    root = tmp_path / "release"
    _make_release(root)
    frames, report = load_sentimix(root, verbose=False)
    assert set(frames) == {"train", "val", "test"}
    assert frames["test"]["label"].notna().all()
    assert any("joined" in n for n in report["notes"])
    assert "spa" not in report["raw_tag_counts"]


def test_train_overlap_with_test_is_removed(tmp_path):
    root = tmp_path / "release"
    _make_release(root)
    # Same text as test tweet 2000, under a new id: it must be removed from train.
    same_as_test = [("yaar", "Hin"), ("movie", "Eng"), ("bahut", "Hin"), ("acchi", "Hin"), ("!", "O"), ("w2000", "Eng")]
    with open(root / "train_14k_split_conll.txt", "a") as f:
        f.write(_tweet(5555, "positive", same_as_test))
    frames, report = load_sentimix(root, verbose=False)
    assert report["train_removed_overlap_with_val_test"] >= 1
    assert "5555" not in set(frames["train"]["id"])


def test_missing_test_labels_fall_back_to_train_split(tmp_path):
    root = tmp_path / "release"
    _make_release(root, n_train=90)
    (root / "test_labels_hinglish.txt").unlink()
    frames, report = load_sentimix(root, fallback_size=15, verbose=False)
    assert len(frames["test"]) == 15
    assert any("carved" in n for n in report["notes"])


@pytest.mark.parametrize(
    "tags, expected",
    [(["Hin", "Hin", "O"], 0.0), (["Hin", "Eng"], 50.0), (["Hin", "Hin", "Hin", "Eng", "O"], 25.0), (["O"], 0.0)],
)
def test_code_mixing_index(tags, expected):
    assert code_mixing_index(tags) == pytest.approx(expected)


def test_writing_style():
    assert writing_style(["yaar", "movie"], ["Hin", "Eng"]) == "code_mixed_roman"
    assert writing_style(["यार", "movie"], ["Hin", "Eng"]) == "code_mixed_native"
    assert writing_style(["yaar", "kya"], ["Hin", "Hin"]) == "romanized_hindi"
    assert writing_style(["nice", "movie"], ["Eng", "Eng"]) == "english"


def test_mojibake_test_file_is_repaired(tmp_path):
    """The official test file is UTF-8 text read as Windows-1252."""
    from src.data_loading import count_mojibake

    def broken(s):
        return s.encode("utf-8").decode("cp1252")

    p = tmp_path / "test.txt"
    p.write_text(
        f"meta\t1\tpositive\ntou\tHin\n{broken('😅')}\tO\nwait\tEng\n{broken('…')}\tO\n\n", encoding="utf-8"
    )
    tweets = parse_conll(p)
    assert tweets[0]["tokens"] == ["tou", "😅", "wait", "…"]
    assert count_mojibake([t["text"] for t in tweets]) == 0
    assert count_mojibake([broken("yaar 😂")]) == 1
