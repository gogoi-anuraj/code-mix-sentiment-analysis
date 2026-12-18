"""Page 2: score a CSV file, and the project's saved results."""

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import RESULTS_DIR, SENTIMENT_COLORS, load_pipeline, model_picker, page_style

MAX_ROWS = 2000
page_style()
st.title("Batch and results")
app = load_pipeline()
model, approach = model_picker(app, "batch")

tab_batch, tab_results = st.tabs(["Score a CSV file", "Project results"])

# ====================================================================== batch scoring
with tab_batch:
    st.write(f"Upload a CSV with a text column (and, optionally, a label column with negative / neutral / positive). "
             f"Up to {MAX_ROWS:,} rows.")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        df = pd.read_csv(up)
        if df.empty:
            st.warning("The file has no rows.")
            st.stop()
        guess = next((c for c in df.columns if c.lower() in ("text", "tweet", "sentence", "review")), df.columns[0])
        c1, c2 = st.columns(2)
        text_col = c1.selectbox("Text column", list(df.columns), index=list(df.columns).index(guess))
        label_options = ["(none)"] + [c for c in df.columns if c != text_col]
        lguess = next((c for c in label_options if c.lower() in ("label", "sentiment", "gold")), "(none)")
        label_col = c2.selectbox("Label column (optional)", label_options, index=label_options.index(lguess))
        if len(df) > MAX_ROWS:
            st.info(f"Using the first {MAX_ROWS:,} of {len(df):,} rows.")
            df = df.head(MAX_ROWS)
        if st.button("Score file", type="primary"):
            with st.spinner(f"Scoring {len(df):,} rows..."):
                out = app.predict_batch(df[text_col].tolist(), model=model, approach=approach)
            if label_col != "(none)":
                out.insert(1, "label", df[label_col].astype(str).str.strip().str.lower().values)
            st.session_state.batch = out
    out = st.session_state.get("batch")
    if out is not None:
        st.dataframe(out, width="stretch", height=300)
        st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode("utf-8"),
                           "bhashamix_predictions.csv", "text/csv")
        a, b = st.columns(2)
        counts = out["prediction"].value_counts().reindex(app.labels, fill_value=0)
        fig = go.Figure(go.Bar(x=[l.capitalize() for l in counts.index], y=counts.values, text=counts.values,
                               textposition="outside", cliponaxis=False,
                               marker_color=[SENTIMENT_COLORS[l] for l in counts.index]))
        fig.update_layout(title="Predicted sentiment", height=300, margin=dict(t=40, b=10), yaxis_title="rows")
        a.plotly_chart(fig, width="stretch", theme="streamlit")
        style = out["writing_style"].value_counts()
        fig = go.Figure(go.Bar(x=style.values, y=style.index, orientation="h", marker_color="#257de0",
                               text=style.values, textposition="outside", cliponaxis=False))
        fig.update_layout(title="Writing style", height=300, margin=dict(t=40, b=10, r=30), xaxis_title="rows")
        fig.update_yaxes(autorange="reversed")
        b.plotly_chart(fig, width="stretch", theme="streamlit")
        st.caption(f"Average Code-Mixing Index: {out['cmi'].mean():.1f} (0 = one language, 50 = an even mix).")

        if "label" in out:
            from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

            from src.evaluate import compute_metrics

            ok = out["prediction"].notna() & out["label"].isin(app.labels)
            st.subheader("Accuracy on your labels")
            if ok.sum() == 0:
                st.warning("No rows have a label of negative, neutral or positive.")
            else:
                y, p = out.loc[ok, "label"], out.loc[ok, "prediction"]
                m = compute_metrics(y, p, app.labels)
                k1, k2, k3 = st.columns(3)
                k1.metric("Macro-F1", f"{m['macro_f1'] * 100:.1f}")
                k2.metric("Accuracy", f"{m['accuracy'] * 100:.1f}")
                k3.metric("Rows scored", f"{int(ok.sum()):,}")
                pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=app.labels, zero_division=0)
                st.dataframe(pd.DataFrame({"class": app.labels, "precision": (pr * 100).round(1),
                                           "recall": (rc * 100).round(1), "F1": (f1 * 100).round(1), "rows": sup}),
                             hide_index=True)
                cm = confusion_matrix(y, p, labels=app.labels)
                fig = go.Figure(go.Heatmap(z=cm, x=[l.capitalize() for l in app.labels],
                                           y=[l.capitalize() for l in app.labels], colorscale=[[0, "#f4f8fe"], [1, "#1757ac"]],
                                           text=cm, texttemplate="%{text}", showscale=False,
                                           hovertemplate="true %{y}, predicted %{x}: %{z}<extra></extra>"))
                fig.update_layout(title="Confusion matrix", height=330, xaxis_title="predicted", yaxis_title="true",
                                  margin=dict(t=40, b=10))
                fig.update_yaxes(autorange="reversed")
                st.plotly_chart(fig, width="content", theme="streamlit")

# ====================================================================== saved results
with tab_results:
    meta = app.meta
    st.write("Numbers from the project's own runs (SentiMix Hinglish: 13,961 training, 3,000 validation and "
             "3,000 test tweets). Macro-F1 is the main metric.")
    scores = meta.get("scores", {})
    if scores:
        st.subheader("Models in this app")
        st.dataframe(pd.DataFrame([{"model": k, **v} for k, v in scores.items()]), hide_index=True)
    figures = [("Model comparison (validation)", "part7_all_models_val.png",
                "MuRIL is the only model clearly above TF-IDF; the LSTMs never beat it."),
               ("Does transliteration help?", "part8a_transliteration.png",
                "Approach B changed scores by 0 to +1.5 points depending on the split; averaging A and B (C) helped "
                "most, though on validation no more than averaging two A models."),
               ("Reading Devanagari reviews (zero-shot)", "part8a_zero_shot.png",
                "Counting neutral answers as wrong (the reviews are only positive or negative), every model sits near "
                "the majority baseline. Asked only positive vs negative (Part 8b), MuRIL trained with Approach B "
                "reached about 73, while models trained on Roman text alone were near chance."),
               ("Robustness to noisy text", "part8b_robustness.png",
                "Dropped vowels (bahut → bht) hurt every model most; MuRIL is the most robust overall."),
               ("Size, speed and accuracy", "part8b_efficiency.png",
                "MuRIL is the most accurate and about 50× slower than TF-IDF, still well under a second per sentence."),
               ("MuRIL calibration", "part7_calibration.png", "How honest MuRIL's confidence is on test.")]
    shown = 0
    for title, name, note in figures:
        path = RESULTS_DIR / "figures" / name
        if path.exists():
            st.subheader(title)
            st.image(str(path), width="stretch")
            st.caption(note)
            shown += 1
    if not shown:
        st.info("Result figures are not bundled with this deployment.")
    summary = RESULTS_DIR / "part8b_summary.json"
    if summary.exists():
        s = json.loads(summary.read_text(encoding="utf-8"))
        with st.expander("Significance tests (paired bootstrap)"):
            st.dataframe(pd.DataFrame(s["significance"]), hide_index=True)
