"""Shared loading, colours and small HTML helpers for both app pages."""

from __future__ import annotations

import html
import json
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import APPROACHES, MODELS, TAG_NAMES, BhashaMix, download_bundle, load_muril  # noqa: E402
from src.utils import hf_token, load_config  # noqa: E402

# Sentiment is a polarity: two opposite hues and a gray midpoint. Language tags are identities.
SENTIMENT_COLORS = {"negative": "#ec4647", "neutral": "#9a9a9a", "positive": "#257de0"}
TAG_COLORS = {"Hin": "#257de0", "Eng": "#f47230", "O": "#9a9a9a"}
RESULTS_DIR = ROOT / "results"

EXAMPLES = [
    "movie ekdum bakwas thi yaar 😤",
    "Kya mast gaana hai, loved it ❤️",
    "Kal India vs Pakistan match hai at 7 pm",
    "यह फ़िल्म बहुत अच्छी है",
    "@user sir aap jaise neta ki zarurat hai desh ko 🙏",
    "service itni slow thi, never ordering again",
]


@st.cache_resource(show_spinner="Loading models (first start downloads about 1 GB, about a minute)...")
def load_pipeline() -> BhashaMix:
    """Build the pipeline once per server.

    Sources, in order:
      BHASHAMIX_DEV_FAKE=1   tiny synthetic models (UI testing, no downloads; needs the tests/ folder)
      BHASHAMIX_BUNDLE       a local app_models/ folder; BHASHAMIX_MURIL a local MuRIL folder or Hub repo
      otherwise              app_models/ and MuRIL from the Hub repo in configs/config.yaml
    """
    cfg = load_config()
    token = hf_token()
    if not token:                       # Streamlit Community Cloud: Settings -> Secrets -> HF_TOKEN = "..."
        try:
            token = st.secrets.get("HF_TOKEN")
        except Exception:
            token = None
    if os.environ.get("BHASHAMIX_DEV_FAKE"):
        sys.path.insert(0, str(ROOT / "tests"))
        import tempfile

        from app_fixtures import FakeEngine, make_bundle

        cfg_fake, bundle, muril = make_bundle(Path(tempfile.mkdtemp()))
        return BhashaMix(cfg_fake, bundle, muril=muril, transliterator=FakeEngine())
    bundle = Path(os.environ["BHASHAMIX_BUNDLE"]) if os.environ.get("BHASHAMIX_BUNDLE") else download_bundle(cfg, token)
    muril_src = os.environ.get("BHASHAMIX_MURIL") or cfg["transformer"]["hub_repo"]
    muril = None
    if muril_src and os.environ.get("BHASHAMIX_NO_MURIL") != "1":
        try:
            muril = load_muril(muril_src, token, dtype=cfg.get("app", {}).get("muril_dtype"))
        except Exception as e:          # app still works with the small models
            st.warning(f"MuRIL could not be loaded ({type(e).__name__}); using the smaller models only.")
    return BhashaMix(cfg, bundle, muril=muril)


def model_picker(app: BhashaMix, key: str) -> tuple[str, str]:
    """Sidebar model + approach choice, limited to what this deployment can run."""
    avail = app.available()
    keys = list(avail)
    model = st.sidebar.selectbox("Model", keys, format_func=lambda k: MODELS[k]["name"], key=f"{key}_model",
                                 help="MuRIL is the most accurate (Part 8b). The char BiLSTM is the one with "
                                      "attention weights, and the only one trained on both inputs.")
    approach = st.sidebar.radio("Input", avail[model], format_func=lambda a: APPROACHES[a], key=f"{key}_approach",
                                help="A reads the text as typed. B first turns Hindi words into Devanagari. "
                                     "C averages the A and B models.")
    if model != "char_lstm":
        st.sidebar.caption("Approaches B and C are offered for the char BiLSTM only: for MuRIL, Part 8 found "
                           "that B's gain did not hold on validation, and it would need a second 900 MB model.")
    return model, approach


def page_style() -> None:
    st.markdown("""<style>
      .bm-chip {display:inline-block; margin:2px 3px; padding:3px 8px; border-radius:6px; line-height:1.25;
                text-align:center; font-size:0.95rem;}
      .bm-chip small {display:block; font-size:0.68rem; opacity:0.75; letter-spacing:0.02em;}
      .bm-badge {display:inline-block; padding:6px 16px; border-radius:8px; font-weight:700; font-size:1.6rem;
                 color:#fff;}
      .bm-key span {margin-right:14px; font-size:0.85rem;}
      .bm-swatch {display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:5px;}
      .bm-text {font-size:1.05rem; padding:10px 12px; border-radius:8px; border:1px solid rgba(128,128,128,0.25);}
    </style>""", unsafe_allow_html=True)


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha:.2f})"


def badge(label: str) -> str:
    return f'<span class="bm-badge" style="background:{SENTIMENT_COLORS[label]}">{html.escape(label.capitalize())}</span>'


def tag_chips(tokens: list[str], tags: list[str]) -> str:
    chips = "".join(
        f'<span class="bm-chip" style="background:{_rgba(TAG_COLORS[g], 0.18)}; border-bottom:3px solid {TAG_COLORS[g]}">'
        f'{html.escape(t)}<small>{TAG_NAMES[g]}</small></span>' for t, g in zip(tokens, tags))
    key = "".join(f'<span><span class="bm-swatch" style="background:{c}"></span>{TAG_NAMES[g]}</span>'
                  for g, c in TAG_COLORS.items())
    return f'<div>{chips}</div><div class="bm-key" style="margin-top:6px">{key}</div>'


def attention_heatmap(tokens: list[str], weights: list[float]) -> str:
    top = max(weights) if weights else 1.0
    chips = "".join(
        f'<span class="bm-chip" title="attention {w:.3f}" style="background:{_rgba("#257de0", 0.08 + 0.72 * w / top)}">'
        f'{html.escape(t)}<small>{w * 100:.0f}%</small></span>' for t, w in zip(tokens, weights))
    return f"<div>{chips}</div>"


def results_file(name: str):
    path = RESULTS_DIR / name
    if not path.exists():
        return None
    return json.loads(path.read_text()) if path.suffix == ".json" else path
