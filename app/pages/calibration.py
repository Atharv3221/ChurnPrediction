"""Calibration: are the churn probabilities honest, and does the textbook threshold work once they are?"""
import plotly.graph_objects as go
import streamlit as st

from churn.cost.calibration import reliability_bins
from churn.cost.core import MODELS
from churn.paths import PLOTS_DIR
from components import data, state, ui
from components.fmt import money, pct, prob
from components.theme import c, model_color, show

s = state.current()
cal = data.artifact_json("calibration.json")
ui.header("Calibration", "Class weighting inflates churn probabilities. Calibration (fitted on out-of-fold training "
          "predictions, never on validation or test) brings them back to observed churn rates.")
if cal is None:
    st.info("artifacts/calibration.json not found. Run the pipeline first.")
    st.stop()

METHODS = {"uncalibrated": "Uncalibrated", "platt": "Platt (sigmoid)", "isotonic": "Isotonic"}
res = cal["models"][s.model]
saved = res["saved_method"]
method = st.radio("Probabilities", list(METHODS), format_func=METHODS.get, horizontal=True, key="cal_method",
                  index=list(METHODS).index(saved if s.calibrated else "uncalibrated"))

m_test, m_val = res["metrics"]["test"][method], res["metrics"]["val"][method]
ui.cards([{"label": "Expected calibration error (test)", "value": f"{m_test['ece']:.3f}", "accent": True,
           "context": f"validation {m_val['ece']:.3f}"},
          {"label": "Brier score (test)", "value": f"{m_test['brier']:.3f}", "context": f"validation {m_val['brier']:.3f}"},
          {"label": "Mean predicted churn", "value": pct(m_test["mean_proba"]),
           "context": f"observed {pct(m_test['churn_rate'])}"},
          {"label": "ROC-AUC (test)", "value": f"{m_test['roc_auc']:.3f}", "context": "ranking barely changes"}])

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("Reliability diagram (test)")
    available = {"uncalibrated": False, saved: True}
    if method in available:
        y, p = data.arrays(s.model, "test", available[method])
        b = reliability_bins(y, p)
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
                        line=dict(color=c("muted"), dash="dot", width=1), hoverinfo="skip")
        fig.add_scatter(x=[r[0] for r in b], y=[r[1] for r in b], mode="lines+markers", name=METHODS[method],
                        line=dict(color=model_color(s.model), width=2.5),
                        marker=dict(size=[6 + 18 * (r[2] / max(x[2] for x in b)) ** 0.5 for r in b]),
                        customdata=[r[2] for r in b],
                        hovertemplate="mean predicted %{x:.2f}<br>observed churn %{y:.2f}<br>%{customdata} customers"
                                      "<extra></extra>")
        fig.update_layout(xaxis=dict(title="Mean predicted churn probability", range=[0, 1]),
                          yaxis=dict(title="Observed churn rate", range=[0, 1]))
        show(fig, height=400)
        st.caption("10 equal-width bins; marker size shows how many customers fall in each bin.")
    else:
        st.image(str(PLOTS_DIR / f"calibration_{s.model}.png"), width="stretch")
        st.caption(f"Only the {METHODS[saved]} probabilities are saved per customer for {MODELS[s.model]} (the method "
                   "with the lower validation Brier score), so this method is shown from the report's diagram.")
with right:
    st.subheader("All methods")
    rows = [{"Probabilities": METHODS[m], "ECE test": f"{res['metrics']['test'][m]['ece']:.3f}",
             "Brier test": f"{res['metrics']['test'][m]['brier']:.3f}",
             "ECE val": f"{res['metrics']['val'][m]['ece']:.3f}"} for m in METHODS]
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(f"Saved for the cost rules: {METHODS[saved]}.")

st.subheader("Textbook threshold vs threshold swept on validation")
rows = []
for r in res["ratios"][method]:
    rows.append({"C_FN / C_FP": f"{r['ratio']:g}", "Textbook": prob(r["textbook_threshold"]),
                 "Swept (val)": prob(r["swept_threshold"]), "Test cost, swept": money(r["test_cost_swept"]),
                 "Test cost, textbook": money(r["test_cost_textbook"]), "Gap": f"{r['gap']:+,.0f}",
                 "95% interval": f"[{r['gap_ci_low']:+,.0f}, {r['gap_ci_high']:+,.0f}]",
                 "Within noise": "yes" if r["within_noise"] else "no"})
st.dataframe(rows, hide_index=True, width="stretch")
st.caption(f"{MODELS[s.model]}, {METHODS[method]}. Gap = textbook minus swept test cost; positive means the textbook "
           f"threshold is worse. Computed by the pipeline at C_FP = {cal['c_fp']:g}.")

stab = data.artifact_json("threshold_stability.json")
if stab:
    st.subheader("How much a swept threshold moves")
    st.markdown(f"The threshold was re-swept on {stab['n_resamples']:,} bootstrap resamples of the validation set. "
                "Bars span the 5th to 95th percentile; the dot is the mean. The textbook threshold uses no validation "
                "data, so it does not move.")
    labels = {"uncalibrated_swept": "Uncalibrated, swept", "calibrated_swept": "Calibrated, swept",
              "calibrated_textbook": "Calibrated, textbook"}
    cols = st.columns(2, gap="large")
    for col, what, title, fmt in ((cols[0], "threshold", "Chosen threshold", ".2f"),
                                  (cols[1], "test_cost", "Test cost at that threshold", ",.0f")):
        fig = go.Figure()
        for i, (meth, lab) in enumerate(labels.items()):
            rows = sorted((r for r in stab["rows"] if r["model"] == s.model and r["method"] == meth),
                          key=lambda r: r["ratio"])
            color = c("accent") if meth == "calibrated_textbook" else (model_color(s.model) if "uncal" in meth else c("ink"))
            fig.add_scatter(x=[f"{r['ratio']:g}" for r in rows], y=[r[what]["mean"] for r in rows], mode="markers",
                            name=lab, marker=dict(color=color, size=10, symbol=["circle", "square", "diamond"][i]),
                            error_y=dict(type="data", symmetric=False, color=color, thickness=2, width=6,
                                         array=[r[what]["p95"] - r[what]["mean"] for r in rows],
                                         arrayminus=[r[what]["mean"] - r[what]["p5"] for r in rows]),
                            offsetgroup=str(i), hovertemplate=f"{lab}<br>ratio %{{x}}<br>mean %{{y:{fmt}}}<extra></extra>")
        order = [f"{r:g}" for r in sorted(stab["ratios"])]
        fig.update_layout(scattermode="group", xaxis=dict(title="C_FN / C_FP", type="category",
                                                          categoryorder="array", categoryarray=order),
                          yaxis=dict(title=title, tickformat=fmt))
        with col:
            show(fig, height=360)
ui.note("**Flat costs are placeholders.** These comparisons use the pipeline's flat costs at several ratios.")
