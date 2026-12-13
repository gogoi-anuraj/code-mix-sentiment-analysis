"""Preprocessing tests. Most inputs are real SentiMix tweets from the Part 1 EDA."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import clean_tokens, is_noisy, to_transformer_text  # noqa: E402


def run(text, tags=None):
    toks = text.split()
    tags = tags or ["Hin"] * len(toks)
    ct, cg, stats = clean_tokens(toks, tags)
    return ct, cg, stats


def test_tokens_and_tags_stay_aligned():
    ct, cg, _ = run("@ nehantics Haan yaar neha 😔😔 kab karega … https // tco / 5RSlSbZNtt")
    assert len(ct) == len(cg)


def test_mention_with_underscore_pieces_becomes_one_user_token():
    ct, _, st = run("@ news24tvchannel @ sakshijoshii @ vinod _ bansal @ syedzafarBJP kiyu ki media ne")
    assert ct[:4] == ["<user>", "kiyu", "ki", "media"]      # consecutive mentions collapse to one
    assert st["mentions"] == 4
    assert "_" not in ct and "bansal" not in ct


def test_url_variants_all_become_url():
    for url in ["https // t . co / HmH8M7PTaK", "https // tco / 5RSlSbZNtt", "https // t co / XPCzJ7GFqC"]:
        ct, _, _ = run(f"achha hoga {url}")
        assert ct == ["achha", "hoga", "<url>"], (url, ct)


def test_rt_and_truncation_marker_removed():
    ct, _, st = run("RT @ rajarsh29548725 @ MamataOfficial Jai Shree Ram …")
    assert ct == ["<user>", "jai", "shree", "ram"]
    assert st["rt_removed"] == 1 and st["ellipsis_removed"] == 1


def test_hashtag_keeps_word_and_its_tag():
    toks = "Zindabad ! # NewIndia begins".split()
    tags = ["Hin", "O", "O", "Eng", "Eng"]
    ct, cg, _ = clean_tokens(toks, tags)
    assert ct == ["zindabad", "!", "newindia", "begins"]
    assert cg == ["Hin", "O", "Eng", "Eng"]


def test_emojis_split_and_capped_but_never_removed():
    ct, cg, _ = run("yaar 😔😔😔😔 🇮🇳🙏 good😂")
    assert ct == ["yaar", "😔", "😔", "🇮🇳", "🙏", "good", "😂"]
    assert cg[1] == "O" and cg[5] == "Hin"                 # text keeps its tag, emoji gets O


def test_elongation_capped_and_lowercase_only_affects_roman():
    ct, _, st = run("BAHUTTTT acchaaaa !!!!! यार")
    assert ct == ["bahutt", "acchaa", "!!", "यार"]
    assert st["elongations"] == 3


def test_variation_selector_removed_so_hearts_match():
    a, _, _ = run("❤️")
    b, _, _ = run("❤")
    assert a == b


def test_transformer_view():
    ct, _, _ = run("@ amaal you r our jaan ❤ https // t . co / X")
    assert to_transformer_text(ct) == "@user you r our jaan red heart http"


def test_noise_flag_catches_czech_not_hinglish():
    assert is_noisy("nen á vist bolest vztek smutek zmatek osam ě lost beznad ě j")
    assert not is_noisy("Haan yaar neha kab karega woh post")
    assert not is_noisy("café wala scene tha")                  # one accent is allowed


def test_devanagari_retagged_as_hindi():
    ct, cg, st = clean_tokens(["मेरे", "#चम्पारण", "का", "yaar"], ["O", "O", "O", "Hin"])
    assert ct == ["मेरे", "चम्पारण", "का", "yaar"]       # joined hashtag loses its '#'
    assert cg == ["Hin", "Hin", "Hin", "Hin"]
    assert st["devanagari_retagged"] == 3


def test_truncated_link_leftover_absorbed():
    ct, _, _ = run("shekhar gupta confession https // t . co /…")
    assert ct == ["shekhar", "gupta", "confession", "<url>"]
    ct, _, _ = run("wow https // t . co / vd3 …")
    assert ct == ["wow", "<url>"]


def test_curly_apostrophe_matches_straight():
    a, _, _ = run("they aren ’ t real")
    b, _, _ = run("they aren ' t real")
    assert a == b
