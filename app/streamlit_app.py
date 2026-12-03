"""Read-only dashboard for the cost-sensitive churn project.

Everything shown here is read from data/, artifacts/ and results/. Nothing is
retrained: the cost explorer recomputes FN/FP/cost from the saved
validation/test probabilities in artifacts/<model>_probs.csv.

Run from the project root:  streamlit run app/streamlit_app.py
"""
import json
import re
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from churn.cost import core  # noqa: E402  (all cost maths: same grid, tie rule and cost model as the pipeline)
from churn.cost.core import MODELS, CostModel  # noqa: E402
from churn.explain.common import SHAP_MODELS, waterfall_figure  # noqa: E402
from churn.paths import (ARTIFACTS_DIR, CHURN_REASONS, PLOTS_DIR, RAW_DATA, RESULTS_DIR,  # noqa: E402
                         SHAP_ANALYSIS, SHAP_PLOTS_DIR)

DEFAULT_C_FN, DEFAULT_C_FP = 500, 100
DEFAULT_C_OFFER, DEFAULT_ACCEPT = 100, 0.3  # assumptions, as in the pipeline defaults

BLUE, GREY, MUTED, AMBER, GREEN = "#2F6FB3", "#7B8794", "#52606D", "#B7791F", "#2F855A"
INK, GRID_LINE, ROW_HIGHLIGHT = "#1F2933", "#E5E9F0", "#E6EFF9"

CSS = """
<style>
[data-testid="stMetric"] {padding: 14px 16px; border: 1px solid #E2E8F0; border-radius: 8px;}
.placeholder-banner {padding: 6px 12px; border: 1px solid #E2E8F0; border-left: 4px solid #B7791F;
    border-radius: 8px; background: #FDF6E9; color: #1F2933; font-size: 0.9rem; margin-bottom: 1rem;}
#MainMenu, footer, [data-testid="stMainMenu"] {visibility: hidden;}
</style>
"""


# ---------------------------------------------------------------- loading

@st.cache_data
def load_json(name):
    return json.loads((ARTIFACTS_DIR / name).read_text())


@st.cache_data
def load_probs(model):
    return pd.read_csv(ARTIFACTS_DIR / f"{model}_probs.csv")


@st.cache_data
def load_raw_data():
    return pd.read_csv(RAW_DATA)


@st.cache_data
def load_text(path):
    return Path(path).read_text()


@st.cache_data
def load_lr_coefficients():
    obj = joblib.load(ARTIFACTS_DIR / "logistic_regression.joblib")
    coef = obj["model"].coef_.ravel()
    return pd.DataFrame({"feature": obj["feature_names"], "coefficient": coef})


def lower_keys(d):
    """The cost JSONs mix FN/fn and savings_vs_target_nobody/savings_vs_nobody; normalise."""
    out = {k.lower(): v for k, v in d.items()}
    if "savings_vs_target_nobody" in out:
        out.setdefault("savings_vs_nobody", out["savings_vs_target_nobody"])
    return out


# ---------------------------------------------------------------- cost maths (wrappers over churn.cost.core)

def split_arrays(model, split, calibrated=False):
    df = load_probs_calibrated(model) if calibrated else load_probs(model)
    s = df[df["split"] == split]
    return s["y_true"].to_numpy().astype(int), s["proba"].to_numpy()


@st.cache_data
def load_probs_calibrated(model):
    return pd.read_csv(ARTIFACTS_DIR / f"{model}_probs_calibrated.csv")


@st.cache_data
def cltv_values(split, y):
    """Per-customer CLTV and customer IDs, row-aligned with the probability files."""
    return core.load_cltv(split, y)


def cost_curve(y, p, c_fn, c_fp):
    """FN, FP and total cost at every grid threshold, from core.cost_curve."""
    return pd.DataFrame(core.cost_curve(y, p, c_fn, c_fp), columns=["threshold", "fn", "fp", "cost"])


@st.cache_data
def sensitivity_table(c_fp):
    rows = []
    for key, name in MODELS.items():
        yv, pv = split_arrays(key, "val")
        yt, pt = split_arrays(key, "test")
        for r in core.sensitivity(yv, pv, yt, pt, float(c_fp)):
            rows.append({"Model": name, "C_FN": r["c_fn"], "C_FN / C_FP": r["ratio"],
                         "Best threshold (val)": r["val_threshold"], "Test cost": r["test_cost"],
                         "Test recall": r["test_recall"], "Missed churners": r["test_fn"],
                         "False alarms": r["test_fp"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- presentation helpers

def page_header(title, description):
    st.title(title)
    st.markdown(description)
    st.markdown(
        '<div class="placeholder-banner"><b>Cost inputs include assumptions.</b> '
        "Flat mode: C_FN = 500 and C_FP = 100 are placeholders (kept as the baseline). CLTV mode: per-customer "
        "CLTV from the IBM data, with c_offer = 100 and accept_rate = 0.3 as assumptions.</div>",
        unsafe_allow_html=True,
    )


def money(x):
    return f"{x:,.0f}"


def style_chart(fig, height=420):
    fig.update_layout(
        template="plotly_white", height=height, paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="sans-serif", size=14, color=INK),
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0, title=None),
        hoverlabel=dict(bgcolor="white", font_color=INK),
    )
    fig.update_xaxes(gridcolor=GRID_LINE, zeroline=False, showline=False)
    fig.update_yaxes(gridcolor=GRID_LINE, zeroline=False, showline=False)
    return fig


def show_table(df, formats, highlight_col=None, highlight_value=None, height=None):
    # Format numbers to text up front (missing values become a dash) so every column has a single
    # type; a column mixing floats and "–" fails Arrow serialisation.
    df = df.copy()
    for c, f in formats.items():
        df[c] = [f.format(v) if pd.notna(v) else "–" for v in df[c]]
    styler = df.style
    if highlight_col is not None:
        styler = styler.apply(
            lambda row: [f"background-color: {ROW_HIGHLIGHT}" if row[highlight_col] == highlight_value else ""
                         for _ in row], axis=1)
    kwargs = {"height": height} if height else {}
    numeric = {c: st.column_config.Column(alignment="right") for c in formats}
    st.dataframe(styler, hide_index=True, width="stretch", column_config=numeric, **kwargs)


def cost_summary():
    """Model-comparison rows built from artifacts/cost_<model>.json."""
    rows = []
    for key, name in MODELS.items():
        d = load_json(f"cost_{key}.json")
        opt = lower_keys(d["test"]["cost_optimal"])
        rows.append({
            "key": key, "Model": name, "ROC-AUC": d["test_roc_auc"], "PR-AUC": d["test_pr_auc"],
            "Threshold": d["val_optimal_threshold"], "Val cost": d["val_min_cost"],
            "Test cost": opt["total_cost"], "Missed churners (FN)": opt["fn"],
            "False alarms (FP)": opt["fp"], "Recall": opt["recall"],
            "Savings vs nobody": opt["savings_vs_nobody"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- pages

def page_overview():
    page_header("Overview", "Cost-sensitive, explainable churn prediction on the IBM Telco dataset: data, splits and progress.")
    raw = load_raw_data()
    churn_rate = (raw["Churn"] == "Yes").mean()
    sizes = load_json("xgboost_metrics.json")["split_sizes"]
    summary = cost_summary()
    selected = summary.sort_values("Val cost").iloc[0]

    c = st.columns(4)
    c[0].metric("Customers", f"{len(raw):,}")
    c[1].metric("Churn rate", f"{churn_rate:.1%}")
    c[2].metric("Split (train / val / test)", "70 / 15 / 15",
                f"{sizes['train']:,} / {sizes['val']:,} / {sizes['test']:,} customers", delta_color="off", delta_arrow="off")
    c[3].metric(f"Selected: {selected['Model']}", f"t = {selected['Threshold']:.2f}",
                "lowest validation cost", delta_color="off", delta_arrow="off")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Project status")
        st.caption("From the progress table in results/README.md.")
        readme = load_text(RESULTS_DIR / "README.md")
        block = readme.split("## Progress", 1)[1].split("\n## ", 1)[0]
        rows = [[c.strip().replace("**", "") for c in line.strip("|").split("|")]
                for line in block.splitlines() if line.startswith("| ") and not line.startswith("| Stage")]
        for stage, status, _ in rows:
            done = status.lower().startswith("done")
            mark = "[x]" if done else "[ ]"
            extra = status[4:].strip() if done and len(status) > 4 else ""
            st.markdown(f"- {mark} **{stage}** — {'Done' if done else status} {extra}")
    with right:
        st.subheader("How the data is used")
        st.markdown(
            f"- Stratified **70 / 15 / 15** split, `random_state=42`.\n"
            f"- **Validation** ({sizes['val']:,} customers) is used for all tuning and threshold choices.\n"
            f"- **Test** ({sizes['test']:,} customers) is scored once, for reporting only.\n"
            f"- Selected model: **{selected['Model']}** at threshold **{selected['Threshold']:.2f}**, "
            f"which has the lowest validation cost. The three models are statistically tied (paired bootstrap).\n"
            f"- Stage 5 done: per-customer costs from CLTV (see the Cost explorer, Customer view and "
            f"cltv_cost_report.md). Next: SHAP explanations (stage 6)."
        )


def page_models():
    page_header("Model comparison",
                "Test-set results for the three models at their validation cost-optimal thresholds, against two baselines.")
    s = cost_summary()
    selected = s.sort_values("Val cost").iloc[0]["Model"]
    base = lower_keys(load_json("cost_logistic_regression.json")["baselines"]["target_nobody"])
    every = lower_keys(load_json("cost_logistic_regression.json")["baselines"]["target_everyone"])

    best = s[s["Model"] == selected].iloc[0]
    c = st.columns(4)
    c[0].metric(f"Test cost, {selected}", money(best["Test cost"]))
    c[1].metric("Recall", f"{best['Recall']:.1%}")
    c[2].metric("Savings vs contacting nobody", money(best["Savings vs nobody"]),
                f"{best['Savings vs nobody'] / base['total_cost']:.1%} lower cost", delta_arrow="off")
    c[3].metric("Contact-nobody cost", money(base["total_cost"]))

    table = s.drop(columns=["key", "Savings vs nobody"])
    table.insert(1, "Status", np.where(table["Model"] == selected, "Selected", ""))
    baselines = pd.DataFrame([
        {"Model": "Contact nobody", "Status": "Baseline", "Test cost": base["total_cost"],
         "Missed churners (FN)": base["fn"], "False alarms (FP)": base["fp"], "Recall": 0.0},
        {"Model": "Contact everyone", "Status": "Baseline", "Test cost": every["total_cost"],
         "Missed churners (FN)": every["fn"], "False alarms (FP)": every["fp"], "Recall": 1.0},
    ])
    table = pd.concat([table, baselines], ignore_index=True)
    show_table(table, {"ROC-AUC": "{:.3g}", "PR-AUC": "{:.3g}", "Threshold": "{:.2f}", "Val cost": "{:,.0f}",
                       "Test cost": "{:,.0f}", "Missed churners (FN)": "{:,.0f}", "False alarms (FP)": "{:,.0f}",
                       "Recall": "{:.1%}"},
               highlight_col="Status", highlight_value="Selected")
    st.caption(
        f"Costs use C_FN = {DEFAULT_C_FN} and C_FP = {DEFAULT_C_FP}. The selected model has the lowest validation cost; "
        "test cost is reported once and never used for selection. ROC-AUC and PR-AUC are on the test set. "
        "Source: artifacts/cost_<model>.json."
    )


def page_cost_explorer():
    page_header("Cost explorer",
                "Change the costs and the decision threshold to see how missed churners, false alarms and total cost respond.")
    ctrl, info = st.columns(2, gap="large")
    with ctrl:
        model = st.selectbox("Model", list(MODELS), format_func=MODELS.get)
        mode = st.radio("Cost model", ["flat", "cltv"], horizontal=True,
                        format_func={"flat": "Flat (C_FN, C_FP)", "cltv": "Per-customer CLTV"}.get,
                        help="flat: every missed churner costs C_FN and every offer to a non-churner C_FP. "
                             "cltv: a missed churner costs their CLTV; an offer costs c_offer and keeps a contacted "
                             "churner with probability accept_rate.")
        if mode == "flat":
            c_fn = st.slider("C_FN: cost of a missed churner", 50, 3000, DEFAULT_C_FN, step=50)
            c_fp = st.slider("C_FP: cost of an unneeded retention offer", 10, 1000, DEFAULT_C_FP, step=10)
            cm = CostModel("flat", c_fn=float(c_fn), c_fp=float(c_fp))
        else:
            c_offer = st.slider("c_offer: cost of one retention offer (assumption)", 10, 500, DEFAULT_C_OFFER, step=10)
            accept = st.slider("accept_rate: share of contacted churners who stay (assumption)", 0.05, 1.0,
                               DEFAULT_ACCEPT, step=0.05)
            cm = CostModel("cltv", c_offer=float(c_offer), accept_rate=float(accept))

    yv, pv = split_arrays(model, "val")
    yt, pt = split_arrays(model, "test")
    vv, _ = cltv_values("val", yv)
    vt, _ = cltv_values("test", yt)
    counts = cost_curve(yv, pv, 0, 0)[["threshold", "fn", "fp"]]
    curve = counts.assign(cost=core.sweep_totals(pv, *cm.contact_skip_costs(yv, vv)))
    t_opt, opt_cost = core.pick_from_totals(curve.cost.to_numpy())

    with info:
        use_opt = st.checkbox("Use the validation-optimal threshold", value=True)
        t = st.slider("Decision threshold", 0.01, 0.99, t_opt, step=0.01, disabled=use_opt,
                      help="A customer is contacted when the predicted probability is at or above this value.")
        if use_opt:
            t = t_opt
        if mode == "flat":
            extra = f"Theoretical C_FP / (C_FP + C_FN): **{cm.bayes_threshold():.2f}**  \n"
        else:
            thr = cm.bayes_threshold(vt)
            extra = (f"Personal Bayes thresholds c_offer / (accept_rate x CLTV) on test: **{thr.min():.3f} to "
                     f"{thr.max():.3f}** (median {np.median(thr):.3f})  \n")
        st.markdown(f"Validation-optimal threshold: **{t_opt:.2f}** (validation cost {money(opt_cost)})  \n"
                    + extra + f"Threshold in use: **{t:.2f}**")

    st.info("The optimal threshold is chosen on the **validation set only**. Test-set numbers below are for reporting "
            "and are never used to pick the threshold.")

    contact = pt >= t
    r = core.summarise(yt, contact, cm.costs(yt, contact, vt), vt, cm.retained_share())
    nobody = float(cm.costs(yt, np.zeros(len(yt), bool), vt).sum())
    everyone = float(cm.costs(yt, np.ones(len(yt), bool), vt).sum())
    saving = nobody - r["total_cost"]
    c = st.columns(4)
    c[0].metric("Test cost", money(r["total_cost"]))
    c[1].metric("Recall", f"{r['recall']:.1%}")
    c[2].metric("Customers contacted", f"{r['n_contacted']:,}")
    c[3].metric("Savings vs contacting nobody", money(saving),
                f"{saving / nobody:.1%} lower cost" if saving > 0 else "no saving",
                delta_color="normal" if saving > 0 else "off", delta_arrow="off")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curve.threshold, y=curve.cost, mode="lines", name="Validation cost",
                             line=dict(color=BLUE, width=2),
                             customdata=np.c_[curve.fn, curve.fp],
                             hovertemplate="Threshold %{x:.2f}<br>Cost %{y:,.0f}<br>FN %{customdata[0]} · FP %{customdata[1]}<extra></extra>"))
    ymax = curve.cost.max()
    fig.add_trace(go.Scatter(x=[0.5, 0.5], y=[0, ymax], mode="lines", name="Default 0.50",
                             line=dict(color=GREY, width=1.5, dash="dash"), hoverinfo="skip"))
    if mode == "flat":
        t_theory = cm.bayes_threshold()
        fig.add_trace(go.Scatter(x=[t_theory, t_theory], y=[0, ymax], mode="lines",
                                 name=f"Theoretical C_FP/(C_FP+C_FN) = {t_theory:.2f}",
                                 line=dict(color=AMBER, width=2, dash="dot"), hoverinfo="skip"))
    if not use_opt:
        fig.add_trace(go.Scatter(x=[t, t], y=[0, ymax], mode="lines", name=f"Chosen threshold {t:.2f}",
                                 line=dict(color=MUTED, width=1.5), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[t_opt], y=[opt_cost], mode="markers+text",
                             name=f"Validation-optimal threshold {t_opt:.2f}",
                             marker=dict(color=GREEN, size=11, symbol="diamond", line=dict(color="white", width=2)),
                             text=[f"optimal {t_opt:.2f}"], textposition="bottom center", textfont=dict(color=INK)))
    fig.update_xaxes(title="Decision threshold", range=[0, 1], tickvals=np.round(np.arange(0.1, 1.0, 0.1), 1),
                     tickformat=".1f")
    fig.update_yaxes(title="Total cost (validation)", rangemode="tozero", tickformat=",")
    st.subheader(f"Validation cost by threshold: {MODELS[model]} ({cm.label()})")
    st.plotly_chart(style_chart(fig), width="stretch", theme=None)

    st.subheader(f"Test set at threshold {t:.2f}")
    row = {"Missed churners (FN)": r["fn"], "False alarms (FP)": r["fp"], "Churners caught (TP)": r["tp"],
           "Correctly left alone (TN)": r["tn"], "Total cost": r["total_cost"],
           "Contact-nobody cost": nobody, "Contact-everyone cost": everyone}
    if mode == "cltv":
        _, ptc = split_arrays(model, "test", calibrated=True)
        b = cm.bayes_contact(ptc, vt)
        row["CLTV saved"] = r["cltv_saved"]
        row["Per-customer Bayes rule cost (calibrated)"] = float(cm.costs(yt, b, vt).sum())
    table = pd.DataFrame([row])
    show_table(table, {c: "{:,.0f}" for c in table.columns})
    if mode == "cltv":
        st.caption("c_offer and accept_rate are assumptions. The per-customer Bayes rule contacts a customer when the "
                   "calibrated churn probability exceeds c_offer / (accept_rate x CLTV); it needs no threshold sweep.")


def page_customer():
    page_header("Customer view",
                "One test customer at a time: their CLTV, churn probability, personal Bayes threshold and the expected "
                "value of contacting them (CLTV cost model).")
    ctrl = st.columns(3, gap="large")
    model = ctrl[0].selectbox("Model", list(MODELS), format_func=MODELS.get, key="cust_model")
    c_offer = ctrl[1].slider("c_offer (assumption)", 10, 500, DEFAULT_C_OFFER, step=10, key="cust_offer")
    accept = ctrl[2].slider("accept_rate (assumption)", 0.05, 1.0, DEFAULT_ACCEPT, step=0.05, key="cust_accept")
    cm = CostModel("cltv", c_offer=float(c_offer), accept_rate=float(accept))

    yt, pt = split_arrays(model, "test")
    _, ptc = split_arrays(model, "test", calibrated=True)
    vt, ids = cltv_values("test", yt)
    table = pd.DataFrame({"Customer": ids, "CLTV": vt, "Churn probability (calibrated)": ptc,
                          "Raw model score": pt, "Personal threshold": cm.bayes_threshold(vt),
                          "Expected value of contacting": cm.contact_value(ptc, vt)})
    table["Decision"] = np.where(table["Expected value of contacting"] > 0, "Contact", "Leave alone")
    table = table.sort_values("Expected value of contacting", ascending=False).reset_index(drop=True)

    cust = st.selectbox("Customer (sorted by expected value of contacting)", table.Customer,
                        format_func=lambda c: f"{c}  (EV {table.set_index('Customer').loc[c, 'Expected value of contacting']:+,.0f})")
    row = table.set_index("Customer").loc[cust]
    m = st.columns(5)
    m[0].metric("CLTV", money(row["CLTV"]))
    m[1].metric("Churn probability", f"{row['Churn probability (calibrated)']:.1%}",
                f"raw score {row['Raw model score']:.1%}", delta_color="off", delta_arrow="off")
    m[2].metric("Personal threshold", f"{row['Personal threshold']:.1%}",
                "c_offer / (accept_rate x CLTV)", delta_color="off", delta_arrow="off")
    m[3].metric("Expected value of contacting", f"{row['Expected value of contacting']:+,.0f}",
                "p x accept_rate x CLTV - c_offer", delta_color="off", delta_arrow="off")
    m[4].metric("Decision", row["Decision"])
    st.caption("The decision uses the calibrated probability (artifacts/<model>_probs_calibrated.csv). Contact when the "
               "probability is above the personal threshold, equivalently when the expected value is positive.")

    reason = churn_reasons().get(cust)
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.subheader("Stated churn reason")
        if isinstance(reason, str):
            st.markdown(f"**{reason}**")
            st.caption("Self-reported by customers who churned, so it reveals the true outcome. Shown only to check "
                       "explanations; it is never a model input.")
        else:
            st.markdown("None: this customer did not churn.")
    with right:
        st.subheader("What drove this prediction (SHAP)")
        if model in SHAP_MODELS:
            test_row = int(np.flatnonzero(ids == cust)[0])
            fig = waterfall_figure(model, test_row, f"{MODELS[model]}: test row {test_row} ({cust})")
            st.pyplot(fig, width="stretch")
            plt.close(fig)
            st.caption("Contributions to the model's log-odds (raw, uncalibrated output); feature values are shown "
                       "unscaled. Red pushes towards churn, blue away from it.")
        else:
            st.info(f"SHAP values are computed for {' and '.join(SHAP_MODELS.values())} only.")

    st.subheader("All test customers")
    n_contact = int((table.Decision == "Contact").sum())
    st.markdown(f"The rule contacts **{n_contact:,} of {len(table):,}** test customers at these assumptions.")
    show_table(table, {"CLTV": "{:,.0f}", "Churn probability (calibrated)": "{:.1%}", "Raw model score": "{:.1%}",
                       "Personal threshold": "{:.1%}", "Expected value of contacting": "{:+,.0f}"},
               highlight_col="Customer", highlight_value=cust, height=420)


def page_sensitivity():
    page_header("Sensitivity",
                "How the best validation threshold and the test cost move as the cost of a missed churner (C_FN) changes.")
    c_fp = st.slider("C_FP: cost of an unneeded retention offer", 10, 1000, DEFAULT_C_FP, step=10)
    df = sensitivity_table(c_fp)

    styles = {"Logistic Regression": dict(color=BLUE, dash="solid"),
              "MLP": dict(color=GREY, dash="dash"), "XGBoost": dict(color=MUTED, dash="dot")}
    symbols = {"Logistic Regression": "circle", "MLP": "square", "XGBoost": "triangle-up"}
    left, right = st.columns(2, gap="large")
    for col, metric, title, fmt in [(left, "Best threshold (val)", "Best threshold", ".2f"),
                                    (right, "Test cost", "Test cost", ",.0f")]:
        fig = go.Figure()
        for name in MODELS.values():
            d = df[df.Model == name]
            fig.add_trace(go.Scatter(x=d.C_FN, y=d[metric], mode="lines+markers", name=name,
                                     line=dict(width=2, **styles[name]),
                                     marker=dict(size=8, symbol=symbols[name], color=styles[name]["color"]),
                                     hovertemplate=f"{name}<br>C_FN %{{x:,}}<br>{title} %{{y:{fmt}}}<extra></extra>"))
        ticks = [r * c_fp for r in core.SENS_RATIOS]
        fig.update_xaxes(title="Cost of a missed churner (C_FN)", type="log", tickvals=ticks,
                         ticktext=[f"{v:,.0f}" for v in ticks])
        fig.update_yaxes(title=title, tickformat=fmt, rangemode="tozero")
        with col:
            st.subheader(title)
            st.plotly_chart(style_chart(fig, 380), width="stretch", theme=None)

    show_table(df, {"C_FN": "{:,.0f}", "C_FN / C_FP": "{:.3g}", "Best threshold (val)": "{:.2f}",
                    "Test cost": "{:,.0f}", "Test recall": "{:.1%}", "Missed churners": "{:,.0f}",
                    "False alarms": "{:,.0f}"},
               highlight_col="Model", highlight_value="Logistic Regression", height=35 * (len(df) + 1) + 3)
    st.caption("Thresholds are chosen on validation for each C_FN; test cost is then reported at that threshold. "
               "Computed live from artifacts/<model>_probs.csv. Logistic Regression is the selected model (highlighted).")


# Rows of plots: compact figures share a row, the wide multi-panel figures get the full width.
EDA_PLOTS = [
    [("churn_distribution.png", "Churn distribution: 26.5% of customers churned, so the classes are imbalanced."),
     ("correlation_heatmap.png", "Correlation between the numeric features and churn.")],
    [("churn_rate_by_category.png", "Churn rate for every categorical feature.")],
    [("numeric_distributions.png", "Tenure, MonthlyCharges and TotalCharges distributions by churn.")],
    [("numeric_boxplots.png", "Numeric features against churn.")],
]


@st.cache_data
def churn_rates_by_category():
    text = load_text(RESULTS_DIR / "eda_report.txt")
    block = text.split("CHURN RATE BY CATEGORY (%)", 1)[1].split("=" * 70, 2)[1]
    rows, feature = [], None
    for line in block.splitlines():
        line = line.rstrip()
        if not line or line == feature:
            continue
        if line.endswith(":"):
            feature = line[:-1]
            continue
        m = re.match(r"(.+?)\s+([\d.]+)$", line)
        if m and feature:
            rows.append({"Feature": feature, "Category": m.group(1), "Churn rate": float(m.group(2)) / 100})
    return pd.DataFrame(rows)


def page_eda():
    page_header("Exploratory data analysis", "Charts and churn rates from the EDA step (results/plots and results/eda_report.txt).")
    rates = churn_rates_by_category()
    top = rates.sort_values("Churn rate", ascending=False).head(8)
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Highest churn rates by category")
        show_table(top, {"Churn rate": "{:.1%}"})
    with right:
        st.subheader("Look up a feature")
        feat = st.selectbox("Feature", rates["Feature"].unique(), index=int(np.argmax(rates["Feature"].unique() == "Contract")))
        show_table(rates[rates.Feature == feat].sort_values("Churn rate", ascending=False), {"Churn rate": "{:.1%}"})

    for row in EDA_PLOTS:
        cols = st.columns(len(row), gap="large")
        for col, (fname, caption) in zip(cols, row):
            with col:
                st.image(str(PLOTS_DIR / fname), width="stretch")
                st.caption(caption)


REPORTS = ["logistic_regression.md", "mlp.md", "xgboost.md", "cost_logistic_regression.md", "cost_mlp.md",
           "cost_xgboost.md", "cost_comparison.md", "calibration_report.md",
           "cltv_cost_report.md", "budget_targeting_report.md",
           "shap_report.md"]


def render_markdown(md):
    """st.markdown cannot resolve relative image links, so render those with st.image."""
    for part in re.split(r"(!\[[^\]]*\]\([^)]+\))", md):
        m = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", part)
        if m:
            path = RESULTS_DIR / m.group(2)
            if path.exists():
                st.image(str(path), width="stretch")
                st.caption(m.group(1))
        elif part.strip():
            st.markdown(part)


def page_reports():
    page_header("Reports", "The generated markdown reports from results/, rendered as written.")
    name = st.selectbox("Report", REPORTS)
    with st.container(border=True):
        render_markdown(load_text(RESULTS_DIR / name))


def page_coefficients():
    page_header("Logistic Regression coefficients",
                "The features that push the selected model's churn prediction up or down most strongly.")
    n = st.slider("Features per side", 5, 15, 10)
    coefs = load_lr_coefficients()
    top = pd.concat([coefs.nlargest(n, "coefficient"), coefs.nsmallest(n, "coefficient")])
    top = top.sort_values("coefficient")
    raises = top.coefficient > 0
    fig = go.Figure()
    for mask, name, color in [(~raises, "Lowers churn odds", GREY), (raises, "Raises churn odds", BLUE)]:
        d = top[mask]
        fig.add_trace(go.Bar(x=d.coefficient, y=d.feature, orientation="h", name=name, marker_color=color,
                             hovertemplate="%{y}<br>coefficient %{x:.3f}<extra></extra>"))
    fig.update_layout(barmode="overlay", bargap=0.25)
    fig.update_xaxes(title="Coefficient (log-odds per unit)")
    fig.update_yaxes(title=None, categoryorder="array", categoryarray=list(top.feature))
    st.plotly_chart(style_chart(fig, 28 * len(top) + 140), width="stretch", theme=None)
    st.caption("Continuous features are standardised (z-scores), binary flags are 0/1, so magnitudes are comparable "
               "within each group. Coefficients describe association in this model, not causation. "
               "Source: artifacts/logistic_regression.joblib.")


CAL_METHODS = {"uncalibrated": "Uncalibrated", "platt": "Platt (sigmoid)", "isotonic": "Isotonic"}


def page_calibration():
    page_header("Calibration",
                "Do calibrated probabilities make the textbook threshold C_FP / (C_FP + C_FN) as good as the "
                "threshold swept on validation?")
    path = ARTIFACTS_DIR / "calibration.json"
    if not path.exists():
        st.info("artifacts/calibration.json not found. Run the pipeline (calibration stage) first.")
        return
    cal = load_json("calibration.json")
    c_fn, c_fp = cal["c_fn"], cal["c_fp"]
    st.caption(f"Calibrators were fitted on {cal['n_folds']}-fold out-of-fold predictions on the training set, never "
               f"on validation or test. Costs used: C_FN = {money(c_fn)}, C_FP = {money(c_fp)}, textbook threshold "
               f"{c_fp / (c_fp + c_fn):.3f}. Source: artifacts/calibration.json.")

    rows = []
    for key, name in MODELS.items():
        for m, label in CAL_METHODS.items():
            t, r = cal["models"][key]["metrics"]["test"][m], cal["models"][key]["main"][m]
            rows.append({"Model": name, "Calibration": label, "Test Brier": t["brier"], "Test ECE": t["ece"],
                         "Swept thr (val)": r["swept_threshold"], "Test cost (swept)": r["test_cost_swept"],
                         "Test cost (textbook)": r["test_cost_textbook"], "Gap": r["gap"],
                         "Gap 95% CI": f"[{r['gap_ci_low']:+,.0f}, {r['gap_ci_high']:+,.0f}]",
                         "Within noise": "yes" if r["within_noise"] else "no"})
    st.subheader("Textbook vs swept threshold")
    st.caption("Gap = test cost at the textbook threshold minus test cost at the validation-swept threshold "
               "(positive = textbook is worse). Within noise = the paired-bootstrap 95% CI of the gap contains 0.")
    show_table(pd.DataFrame(rows), {"Test Brier": "{:.4f}", "Test ECE": "{:.4f}", "Swept thr (val)": "{:.2f}",
                                    "Test cost (swept)": "{:,.0f}", "Test cost (textbook)": "{:,.0f}",
                                    "Gap": "{:+,.0f}"},
               highlight_col="Calibration", highlight_value="Uncalibrated")

    st.subheader("Across cost ratios")
    model = st.selectbox("Model", list(MODELS), format_func=MODELS.get, key="cal_model")
    ratio_rows = []
    for m, label in CAL_METHODS.items():
        for r in cal["models"][model]["ratios"][m]:
            ratio_rows.append({"Calibration": label, "C_FN / C_FP": r["ratio"], "Textbook thr": r["textbook_threshold"],
                               "Swept thr (val)": r["swept_threshold"], "Test cost (swept)": r["test_cost_swept"],
                               "Test cost (textbook)": r["test_cost_textbook"], "Gap": r["gap"],
                               "Within noise": "yes" if r["within_noise"] else "no"})
    show_table(pd.DataFrame(ratio_rows), {"C_FN / C_FP": "{:g}", "Textbook thr": "{:.3f}", "Swept thr (val)": "{:.2f}",
                                          "Test cost (swept)": "{:,.0f}", "Test cost (textbook)": "{:,.0f}",
                                          "Gap": "{:+,.0f}"},
               highlight_col="Calibration", highlight_value="Uncalibrated", height=35 * (len(ratio_rows) + 1) + 3)

    st.subheader("Reliability diagrams (test)")
    cols = st.columns(len(MODELS), gap="large")
    for col, (key, name) in zip(cols, MODELS.items()):
        with col:
            png = PLOTS_DIR / f"calibration_{key}.png"
            if png.exists():
                st.image(str(png), width="stretch")
                st.caption(f"{name}. Points on the diagonal are perfectly calibrated.")

    st.subheader("Conclusion")
    st.markdown("\n".join(f"- {x}" for x in cal["conclusion"]))


@st.cache_data
def mean_train_cltv():
    return core.train_mean_cltv()


def page_budget():
    page_header("Budget targeting",
                "The campaign can contact only K% of customers. Choose them by churn risk or by expected profit and "
                "see what each choice earns on the test set (CLTV cost model, calibrated probabilities).")
    mean_v = mean_train_cltv()
    ctrl = st.columns(3, gap="large")
    with ctrl[0]:
        model = st.selectbox("Model", list(MODELS), format_func=MODELS.get, key="bud_model")
        K = st.slider("Budget K: % of test customers contacted", 1, 50, 10, key="bud_k")
    with ctrl[1]:
        by = st.radio("Ranking", ["risk", "profit"], key="bud_rank",
                      format_func={"risk": "(i) by churn probability p",
                                   "profit": "(ii) by expected profit p x accept_rate x CLTV - c_offer"}.get)
    with ctrl[2]:
        frac = st.number_input("offer_frac: c_offer as a share of mean training CLTV (assumption)", 0.001, 1.0,
                               DEFAULT_C_OFFER / mean_v, step=0.005, format="%.4f", key="bud_frac",
                               help="The default equals the pipeline default c_offer = 100.")
        accept = st.slider("accept_rate (assumption)", 0.05, 1.0, DEFAULT_ACCEPT, step=0.05, key="bud_accept")
    cm = CostModel("cltv", c_offer=core.offer_from_frac(frac, mean_v), accept_rate=float(accept))
    st.caption(f"c_offer = {frac:.4f} x mean training CLTV {mean_v:,.2f} = **{cm.c_offer:,.2f}**.")

    yt, _ = split_arrays(model, "test")
    _, ptc = split_arrays(model, "test", calibrated=True)
    vt, ids = cltv_values("test", yt)
    k = int(round(len(yt) * K / 100))
    nobody = float(cm.costs(yt, np.zeros(len(yt), bool), vt).sum())
    res = {}
    for r in ("risk", "profit"):
        c = core.budget_contact(ptc, k, r, vt, cm)
        res[r] = core.summarise(yt, c, cm.costs(yt, c, vt), vt, cm.retained_share())
        res[r]["profit"] = nobody - res[r]["total_cost"]
    other = "profit" if by == "risk" else "risk"
    m = st.columns(4)
    m[0].metric("Customers contacted", f"{k:,}")
    m[1].metric("Profit vs contacting nobody", money(res[by]["profit"]),
                f"{res[by]['profit'] - res[other]['profit']:+,.0f} vs the other ranking", delta_arrow="off",
                delta_color="normal")
    m[2].metric("Churners reached", f"{res[by]['tp']:,}", f"{res[by]['tp'] - res[other]['tp']:+,} vs the other ranking",
                delta_color="off", delta_arrow="off")
    m[3].metric("CLTV saved (expected)", money(res[by]["cltv_saved"]))
    st.caption("Profit and churners reached are realised on the test set for illustration; nothing is tuned on test. "
               "With the same budget, c_offer cancels from the difference between the two rankings. The report "
               "(budget_targeting_report.md) has the bootstrap confidence intervals.")

    order = core.rank_order(ptc, by, vt, cm)[:k]
    table = pd.DataFrame({"Rank": np.arange(1, k + 1), "Customer": ids[order], "CLTV": vt[order],
                          "Churn probability (calibrated)": ptc[order],
                          "Expected profit of contacting": cm.contact_value(ptc[order], vt[order])})
    st.subheader(f"Selected customers ({k:,})")
    show_table(table, {"CLTV": "{:,.0f}", "Churn probability (calibrated)": "{:.1%}",
                       "Expected profit of contacting": "{:+,.0f}"}, height=420)


@st.cache_data
def churn_reasons():
    if not CHURN_REASONS.exists():
        return {}
    df = pd.read_csv(CHURN_REASONS)
    return dict(zip(df.customerID, df.churn_reason))


def page_shap():
    page_header("SHAP explanations",
                "Which features drive each model's churn predictions on the test set, how the two models compare, and "
                "whether the explanations match customers' stated churn reasons.")
    if not SHAP_ANALYSIS.exists():
        st.info("artifacts/shap_analysis.json not found. Run the pipeline (SHAP stage) first.")
        return
    a = load_json(SHAP_ANALYSIS.name)
    st.caption("SHAP values explain the raw (uncalibrated) log-odds. Calibration is monotone, so it does not change "
               "feature rankings. Source: artifacts/shap_<model>_values.csv and artifacts/shap_analysis.json.")

    model = st.radio("Model", list(SHAP_MODELS), format_func=SHAP_MODELS.get, horizontal=True, key="shap_model")
    left, right = st.columns(2, gap="large")
    for col, kind, cap in ((left, "beeswarm", "Each dot is a test customer; colour = feature value."),
                           (right, "bar", "Mean |SHAP| over the test set.")):
        with col:
            st.image(str(SHAP_PLOTS_DIR / f"{kind}_{model}.png"), width="stretch")
            st.caption(cap)
    st.image(str(SHAP_PLOTS_DIR / f"dependence_{model}.png"), width="stretch")
    st.caption("Dependence plots: SHAP value against the raw feature value.")

    st.subheader("Grouped SHAP")
    grouped = ARTIFACTS_DIR / "shap_grouped.json"
    if grouped.exists():
        g = load_json(grouped.name)
        cols = st.columns(len(SHAP_MODELS), gap="large")
        for col, m in zip(cols, SHAP_MODELS):
            with col:
                st.image(str(SHAP_PLOTS_DIR / f"grouped_bar_{m}.png"), width="stretch")
        sp = g["spearman"]
        st.caption(f"SHAP values summed within feature groups (src/churn/explain/feature_groups.py). LR vs XGBoost "
                   f"ranking agreement: Spearman {sp['group_level']:.2f} over {sp['n_groups']} groups "
                   f"(p = {sp['group_level_p']:.2f}) vs {sp['feature_level']:.2f} over {sp['n_features']} features.")
    else:
        st.info("artifacts/shap_grouped.json not found. Run the pipeline (grouped SHAP step) first.")

    st.subheader("Feature rankings compared")
    rank = pd.DataFrame(a["ranks"]["rows"]).rename(columns={
        "feature": "Feature", "lr_shap_rank": "LR SHAP rank", "xgb_shap_rank": "XGBoost SHAP rank",
        "lr_coef_rank": "LR coefficient rank", "lr_mean_abs_shap": "LR mean |SHAP|",
        "xgb_mean_abs_shap": "XGBoost mean |SHAP|", "lr_coef": "LR coefficient"})
    show_table(rank, {"LR SHAP rank": "{:d}", "XGBoost SHAP rank": "{:d}", "LR coefficient rank": "{:d}",
                      "LR mean |SHAP|": "{:.3f}", "XGBoost mean |SHAP|": "{:.3f}", "LR coefficient": "{:+.3f}"})
    sp = a["ranks"]["spearman"]
    st.markdown("Spearman rank correlation over all features: "
                f"LR SHAP vs XGBoost SHAP **{sp['lr_shap_vs_xgb_shap']['all_features']:.2f}**, "
                f"LR SHAP vs LR coefficient **{sp['lr_shap_vs_lr_coef']['all_features']:.2f}**, "
                f"XGBoost SHAP vs LR coefficient **{sp['xgb_shap_vs_lr_coef']['all_features']:.2f}**.")

    st.subheader("Agreement with stated churn reasons")
    st.warning("Weak check: the reason and feature categories are hand-made and reasons are self-reported. No feature "
               "measures competitor offers, so competitor reasons cannot agree.", icon=":material/info:")
    rows = []
    for m, name in SHAP_MODELS.items():
        p = a["reasons"]["models"][m]["permutation"]
        rows.append({"Model": name, "Category": "overall", "Churners": p["n"], "Agreement": p["observed"],
                     "Permutation mean": p["perm_mean"], "p-value": p["p_value"]})
        for c, x in p["per_category"].items():
            rows.append({"Model": name, "Category": c, "Churners": x["n"], "Agreement": x["observed"],
                         "Permutation mean": x["perm_mean"], "p-value": x["p_value"]})
    show_table(pd.DataFrame(rows), {"Churners": "{:,}", "Agreement": "{:.1%}", "Permutation mean": "{:.1%}",
                                    "p-value": "{:.3f}"}, highlight_col="Category", highlight_value="overall")
    st.caption("A churner agrees when one of their top-3 positive SHAP features is in the category of their stated "
               "reason. The baseline shuffles reasons among churners 1,000 times; agreement only means something if it "
               "beats that baseline. Full mappings are in results/shap_report.md.")


PAGES = {
    "Overview": page_overview,
    "Model comparison": page_models,
    "Cost explorer": page_cost_explorer,
    "Sensitivity": page_sensitivity,
    "Calibration": page_calibration,
    "Customer view": page_customer,
    "Budget targeting": page_budget,
    "SHAP explanations": page_shap,
    "EDA": page_eda,
    "Reports": page_reports,
    "LR coefficients": page_coefficients,
}


def main():
    st.set_page_config(page_title="Churn cost dashboard", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("**Churn prediction**")
        page = st.radio("Page", list(PAGES), label_visibility="collapsed")
        st.caption("Read-only view of the saved results. Nothing is retrained.")
    PAGES[page]()


main()
