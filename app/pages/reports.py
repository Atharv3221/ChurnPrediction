"""Reports: the generated reports from results/, rendered as written, with downloads for reports, plots and data."""
import re

import streamlit as st

from churn.paths import ARTIFACTS_DIR, PLOTS_DIR, RESULTS_DIR
from components import data, ui

ui.header("Reports", "Every report the pipeline writes to results/, rendered as written. Use the downloads for the "
          "full files, plots and per-customer data.")

reports = sorted(p.name for p in RESULTS_DIR.glob("*.md"))
default = reports.index("all-result.md") if "all-result.md" in reports else 0
c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
name = c1.selectbox("Report", reports, index=default, key="rep_name")
text = data.report_text(name)
c2.download_button("Download report", text.encode(), file_name=name, mime="text/markdown", width="stretch",
                   icon=":material/download:")


def render(md):
    """st.markdown cannot resolve relative image links, so images are drawn with st.image."""
    for part in re.split(r"(!\[[^\]]*\]\([^)]+\))", md):
        m = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", part)
        if m:
            path = RESULTS_DIR / m.group(2)
            if path.exists():
                st.image(str(path), width="stretch")
                st.caption(m.group(1))
        elif part.strip():
            st.markdown(part)


with st.container(border=True, height=720):
    render(text)

st.subheader("Downloads")
left, right = st.columns(2, gap="large")
with left:
    plots = sorted(str(p.relative_to(PLOTS_DIR)) for p in PLOTS_DIR.rglob("*.png"))
    plot = st.selectbox("Plot", plots, key="rep_plot")
    st.download_button("Download plot", (PLOTS_DIR / plot).read_bytes(), file_name=plot.replace("/", "_"),
                       mime="image/png", icon=":material/download:", key="rep_plot_dl")
with right:
    csvs = sorted(p.name for p in ARTIFACTS_DIR.glob("*.csv"))
    csv = st.selectbox("Data (artifacts/*.csv)", csvs, key="rep_csv")
    st.download_button("Download data", (ARTIFACTS_DIR / csv).read_bytes(), file_name=csv, mime="text/csv",
                       icon=":material/download:", key="rep_csv_dl")
    st.caption("Probabilities per customer, calibrated probabilities, SHAP values and churn reasons, all for the "
               "validation and test splits as saved by the pipeline.")
