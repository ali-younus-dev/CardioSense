"""Heart Disease Risk Prediction System - Streamlit entry point.

Run:  streamlit run app.py
"""
import streamlit as st

from src import ui

st.set_page_config(page_title="CardioSense · Heart Disease Risk", page_icon="❤️", layout="wide",
                   initial_sidebar_state="expanded")
ui.setup_page()

with st.sidebar:
    st.markdown('<div class="side-brand"><div class="logo">❤</div><div><div class="t1">CardioSense</div>'
                '<div class="t2">Heart Disease Risk Prediction</div></div></div>', unsafe_allow_html=True)

PAGES = {
    "Overview": [st.Page("views/home.py", title="Home", icon=":material/home:", default=True)],
    "Analysis": [
        st.Page("views/explorer.py", title="Data Explorer", icon=":material/query_stats:"),
        st.Page("views/models.py", title="Model Arena", icon=":material/leaderboard:"),
        st.Page("views/hybrids.py", title="Hybrid Lab", icon=":material/merge_type:"),
    ],
    "Screening": [
        st.Page("views/predict.py", title="Predict Risk", icon=":material/monitor_heart:"),
        st.Page("views/batch.py", title="Batch Prediction", icon=":material/groups:"),
        st.Page("views/history.py", title="Prediction History", icon=":material/history:"),
    ],
}
current = st.navigation(PAGES, position="hidden")

with st.sidebar:
    for section, items in PAGES.items():
        st.markdown(f'<div class="side-sec">{section}</div>', unsafe_allow_html=True)
        for page in items:
            st.page_link(page)
    st.markdown('<div class="side-note">Educational project · BS(IT) Introduction to Data Science Lab, '
                'Fall 2026.<br>Not a medical device and not a substitute for a doctor\'s diagnosis.</div>',
                unsafe_allow_html=True)

current.run()
