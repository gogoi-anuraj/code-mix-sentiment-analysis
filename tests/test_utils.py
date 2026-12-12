import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import load_config, set_seed  # noqa: E402


def test_config_loads_with_required_sections():
    cfg = load_config()
    for section in ("project", "paths", "data", "preprocessing", "transliteration", "lstm", "tagger", "transformer"):
        assert section in cfg, f"missing section: {section}"
    assert cfg["data"]["labels"] == ["negative", "neutral", "positive"]


def test_paths_are_absolute_and_created():
    cfg = load_config()
    for key, p in cfg["paths"].items():
        assert p.is_absolute(), key
        assert (p.parent if p.suffix else p).exists(), key


def test_set_seed_repeats_random_numbers():
    set_seed(123)
    first = (random.random(), np.random.rand())
    set_seed(123)
    second = (random.random(), np.random.rand())
    assert first == second
