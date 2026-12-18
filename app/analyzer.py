"""Page 1: analyze one sentence."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (EXAMPLES, MODELS, SENTIMENT_COLORS, attention_heatmap, badge, load_pipeline, model_picker,
                    page_style, tag_chips)

page_style()
st.title("BhashaMix")
st.caption("Sentiment for Hinglish as people actually type it: Roman script, Devanagari, or both, with emojis.")

app = load_pipeline()
model, approach = model_picker(app, "analyze")
if app.translit_error:
    st.warning("The transliterator could not be loaded, so Hindi words stay in Roman script "
               f"(normalized text and input B are unchanged). Details: {app.translit_error}")

if "text" not in st.session_state:
    st.session_state.text = EXAMPLES[0]
st.write("**Try an example**")
cols = st.columns(3)
for i, ex in enumerate(EXAMPLES):
    if cols[i % 3].button(ex, key=f"ex{i}", width="stretch"):
        st.session_state.text = ex
text = st.text_area("Your text", key="text", height=90, max_chars=500,
                    placeholder="e.g. movie ekdum bakwas thi yaar 😤")
if not st.button("Analyze", type="primary"):
    if not st.session_state.get("analyzed_once"):
        st.stop()
st.session_state.analyzed_once = True

r = app.analyze(text, model=model, approach=approach)
if "error" in r:
    st.warning(r["error"])
    st.stop()

# ------------------------------------------------------------------ sentiment
st.divider()
left, right = st.columns([1, 1.4])
with left:
    st.markdown(f"**Sentiment** · {MODELS[r['model']]['name']}, input {r['approach']}")
    st.markdown(badge(r["label"]), unsafe_allow_html=True)
    st.metric("Confidence", f"{r['confidence'] * 100:.0f}%")
    if r["low_confidence"]:
        acc = app.meta.get("low_confidence_min_accuracy", 0.5)
        st.info(f"Low confidence: on validation tweets, this model was right less than {acc * 100:.0f}% of the "
                f"time when its confidence was under {r['threshold'] * 100:.0f}%.")
with right:
    labels = list(r["proba"])
    vals = [r["proba"][l] * 100 for l in labels]
    fig = go.Figure(go.Bar(x=vals, y=[l.capitalize() for l in labels], orientation="h",
                           marker_color=[SENTIMENT_COLORS[l] for l in labels],
                           text=[f"{v:.0f}%" for v in vals], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    fig.update_layout(height=190, margin=dict(l=10, r=40, t=30, b=10), xaxis=dict(range=[0, 100], visible=False),
                      title=dict(text="Class probabilities", font=dict(size=14)), bargap=0.35)
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, width="stretch", theme="streamlit", config={"displayModeBar": False})

# ------------------------------------------------------------------ language
st.divider()
st.markdown("**Word languages** (from the token tagger, Part 5)")
st.markdown(tag_chips(r["tokens"], r["tags"]), unsafe_allow_html=True)
c = r["counts"]
total = max(1, sum(c.values()))
m1, m2, m3, m4 = st.columns([1, 1, 1, 1.4])
m1.metric("Hindi words", f"{c['Hin']}")
m1.caption(f"{c['Hin'] / total * 100:.0f}% of tokens")
m2.metric("English words", f"{c['Eng']}")
m2.caption(f"{c['Eng'] / total * 100:.0f}% of tokens")
m3.metric("Code-Mixing Index", f"{r['cmi']:.0f}")
m3.caption("0 = one language, 50 = an even mix")
m4.markdown(f'<div style="font-size:0.875rem">Writing style</div><div style="font-size:1.45rem; padding-top:6px">'
            f'{r["style"]}</div>', unsafe_allow_html=True)

st.markdown("**Normalized text** (Approach B: Hindi words in Devanagari, English words unchanged)")
a, b = st.columns(2)
a.caption("As typed (cleaned)")
a.markdown(f'<div class="bm-text">{" ".join(r["tokens"])}</div>', unsafe_allow_html=True)
b.caption("Normalized")
b.markdown(f'<div class="bm-text">{" ".join(r["norm"])}</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ agreement and importance
st.divider()
a, b = st.columns([1, 1.2])
with a:
    st.markdown("**Do the models agree?**")
    ag = pd.DataFrame(r["agreement"])
    ag["prediction"] = ag["label"].str.capitalize()
    ag["confidence"] = (ag["confidence"] * 100).round(0).astype(int).astype(str) + "%"
    ag["model"] = ag["model"] + " (" + ag["approach"] + ")" + ag["chosen"].map({True: " ← selected", False: ""})
    st.dataframe(ag[["model", "prediction", "confidence"]], hide_index=True, width="stretch")
    if ag["label"].nunique() > 1:
        st.caption("⚠️ The models disagree: treat this prediction with care.")
    else:
        st.caption("✓ All models agree.")
with b:
    if r["attention"]:
        st.markdown(f"**Word importance** (char BiLSTM attention, input {r['attention_approach']})")
        st.markdown(attention_heatmap(r["attention_tokens"], r["attention"]), unsafe_allow_html=True)
        st.caption("Darker = the BiLSTM weighted this word more when deciding. Attention shows where the model "
                   "looked, not a proof of why. MuRIL has no single equivalent, so this comes from the BiLSTM.")

# ------------------------------------------------------------------ latency
with st.expander(f"Latency: {r['total_ms']:.0f} ms in total"):
    lat = pd.DataFrame({"step": list(r["timings"]), "milliseconds": [round(v, 1) for v in r["timings"].values()]})
    st.dataframe(lat, hide_index=True, width="stretch")
    st.caption("New words are transliterated once and then cached, so repeated words are almost free. "
               "Accuracy, precision and recall need true labels: see the Batch and results page.")
