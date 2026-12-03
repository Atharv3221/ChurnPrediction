"""Cached loading of saved artifacts and results. The app only reads files; nothing is recomputed here."""
import json
import re

import pandas as pd
import streamlit as st

from churn.cost import core
from churn.paths import ARTIFACTS_DIR, CHURN_REASONS, PROCESSED_DIR, RAW_DATA, RESULTS_DIR


@st.cache_data(show_spinner=False)
def probs(model, calibrated=False):
    suffix = "_calibrated" if calibrated else ""
    return pd.read_csv(ARTIFACTS_DIR / f"{model}_probs{suffix}.csv")


@st.cache_data(show_spinner=False)
def arrays(model, split, calibrated=False):
    """(y, p) for one split, in the row order shared by every artifact."""
    df = probs(model, calibrated)
    s = df[df["split"] == split]
    return s["y_true"].to_numpy().astype(int), s["proba"].to_numpy()


@st.cache_data(show_spinner=False)
def cltv(split):
    """(CLTV values, customer IDs) for a split, checked against the labels of the probability files."""
    y, _ = arrays("logistic_regression", split)
    return core.load_cltv(split, y)


@st.cache_data(show_spinner=False)
def mean_train_cltv():
    return core.train_mean_cltv()


@st.cache_data(show_spinner=False)
def artifact_json(name):
    path = ARTIFACTS_DIR / name
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_data(show_spinner=False)
def raw_data():
    return pd.read_csv(RAW_DATA)


@st.cache_data(show_spinner=False)
def features(split, kind="raw"):
    return pd.read_csv(PROCESSED_DIR / f"X_{split}_{kind}.csv")


@st.cache_data(show_spinner=False)
def shap_values(model, grouped=False):
    name = f"shap_{model}_grouped.csv" if grouped else f"shap_{model}_values.csv"
    path = ARTIFACTS_DIR / name
    return pd.read_csv(path, index_col="row") if path.exists() else None


@st.cache_data(show_spinner=False)
def churn_reasons():
    if not CHURN_REASONS.exists():
        return {}
    df = pd.read_csv(CHURN_REASONS)
    return dict(zip(df.customerID, df.churn_reason))


@st.cache_data(show_spinner=False)
def report_text(name):
    path = RESULTS_DIR / name
    return path.read_text() if path.exists() else ""


@st.cache_data(show_spinner=False)
def md_table(report, heading):
    """First markdown table after a heading in results/<report>, as text cells (reports are the source of truth)."""
    text = report_text(report)
    m = re.search(rf"^#+ {re.escape(heading)}.*?$", text, flags=re.M)
    if not m:
        return None
    lines = []
    for line in text[m.end():].splitlines():
        if line.startswith("|"):
            lines.append(line)
        elif lines:
            break
    if len(lines) < 2:
        return None
    rows = [[c.strip() for c in l.strip("|").split("|")] for l in lines]
    return pd.DataFrame(rows[2:], columns=rows[0])


@st.cache_data(show_spinner=False)
def lr_coefficients():
    """Logistic Regression coefficients (log-odds per unit; standardised continuous features, 0/1 binaries)."""
    import joblib
    obj = joblib.load(ARTIFACTS_DIR / "logistic_regression.joblib")
    return pd.Series(obj["model"].coef_.ravel(), index=obj["feature_names"])
