"""Churn decision dashboard (read-only).

Entry point: sets up the theme, the global settings in the sidebar and the page navigation. Each page lives in
app/pages/; shared pieces in app/components/. All cost, threshold and ranking maths comes from
src/churn/cost/core.py; the app only reads saved artifacts and results and never retrains.

Run from the project root:  venv/bin/streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "app"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import streamlit as st  # noqa: E402

from components import state, ui  # noqa: E402

st.set_page_config(page_title="Churn decisions", page_icon=str(ROOT / "app" / "static" / "favicon.png"), layout="wide")
ui.light_by_default()
ui.inject_css()
state.init()

PAGES = {
    "Start": [st.Page("pages/overview.py", title="Overview", icon=":material/home:", default=True)],
    "Data and models": [
        st.Page("pages/data_view.py", title="Data", icon=":material/table_chart:"),
        st.Page("pages/models.py", title="Models", icon=":material/stacked_line_chart:"),
    ],
    "Decisions": [
        st.Page("pages/cost_explorer.py", title="Cost explorer", icon=":material/tune:"),
        st.Page("pages/sensitivity.py", title="Sensitivity", icon=":material/grid_on:"),
        st.Page("pages/calibration.py", title="Calibration", icon=":material/straighten:"),
        st.Page("pages/budget.py", title="Budget targeting", icon=":material/payments:"),
    ],
    "Explanations": [
        st.Page("pages/explanations.py", title="Explanations", icon=":material/insights:"),
        st.Page("pages/customer.py", title="Customer view", icon=":material/person_search:"),
    ],
    "Files": [st.Page("pages/reports.py", title="Reports", icon=":material/description:")],
}

# Pages whose maths only makes sense on calibrated probabilities: the sidebar shows the toggle locked on there.
CALIBRATED_ONLY = {"budget": "This page always uses calibrated probabilities: expected profit needs them."}

nav = st.navigation(PAGES)
state.sidebar(locked_calibrated=CALIBRATED_ONLY.get(nav.url_path))
nav.run()
