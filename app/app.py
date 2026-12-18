"""BhashaMix Streamlit app: run with `streamlit run app/app.py` from the repository root."""

import streamlit as st

st.set_page_config(page_title="BhashaMix · Hinglish sentiment", page_icon="💬", layout="wide")
pages = [st.Page("analyzer.py", title="Analyzer", icon="💬", default=True),
         st.Page("batch.py", title="Batch and results", icon="📊")]
st.navigation(pages).run()
