"""Models: ranking quality of all three models, their operating points under the current settings, and whether the
cost differences between them are real."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from churn.cost.core import MODELS
from components import data, decisions, state, ui
from components.fmt import money, pct, prob
from components.theme import MODEL_DASH, c, model_color, show

s = state.current()
ui.header("Models", "Logistic Regression, an MLP and XGBoost, each trained with class weights. Curves use the raw "
          "test-set scores (ranking quality); the table applies the sidebar's cost settings.")

left, right = st.columns(2, gap="large")
roc, pr = go.Figure(), go.Figure()
for key, name in MODELS.items():
    y, p = data.arrays(key, "test")
    j = data.artifact_json(f"cost_{key}.json")
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    width = 3 if key == s.model else 1.6
    roc.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC {j['test_roc_auc']:.3f})",
                    line=dict(color=model_color(key), dash=MODEL_DASH[key], width=width),
                    hovertemplate=f"{name}<br>false positive rate %{{x:.2f}}<br>recall %{{y:.2f}}<extra></extra>")
    pr.add_scatter(x=rec, y=prec, mode="lines", name=f"{name} (AP {j['test_pr_auc']:.3f})",
                   line=dict(color=model_color(key), dash=MODEL_DASH[key], width=width),
                   hovertemplate=f"{name}<br>recall %{{x:.2f}}<br>precision %{{y:.2f}}<extra></extra>")
base = y.mean()
roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color=c("muted"), dash="dot", width=1),
                hoverinfo="skip")
pr.add_hline(y=base, line=dict(color=c("muted"), dash="dot", width=1))
roc.update_layout(xaxis=dict(title="False positive rate", range=[0, 1]), yaxis=dict(title="Recall", range=[0, 1.02]))
pr.update_layout(xaxis=dict(title="Recall", range=[0, 1]), yaxis=dict(title="Precision", range=[0, 1.02]))
with left:
    st.subheader("ROC curve")
    show(roc, height=380)
with right:
    st.subheader("Precision-recall curve")
    show(pr, height=380)
    st.caption(f"Dotted line: the churn rate ({pct(base)}), the precision of random targeting.")

st.subheader("At the selected threshold")
rows = []
for key, name in MODELS.items():
    j = data.artifact_json(f"cost_{key}.json")
    sel = decisions.selected(s, model=key)
    rows.append({"Model": name, "ROC-AUC": f"{j['test_roc_auc']:.3f}", "PR-AUC": f"{j['test_pr_auc']:.3f}",
                 "Threshold (val)": prob(sel["threshold"]), "Validation cost": money(sel["val_cost"]),
                 "Test cost": money(sel["total_cost"]), "Recall": pct(sel["recall"]),
                 "Precision": pct(sel["precision"]), "Contacted": f"{sel['n_contacted']:,}"})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.caption(f"Cost model: {s.cost_model().label()}; {'calibrated' if s.calibrated else 'uncalibrated'} probabilities. "
           "Thresholds are chosen on validation; test is scored once.")

st.subheader("Are the cost differences real?")
boot = data.md_table("cost_comparison.md", "Are the differences real?")
if boot is not None:
    st.dataframe(boot, hide_index=True, width="stretch")
    st.caption("Paired bootstrap on test cost (results/cost_comparison.md), computed by the pipeline at its flat "
               "costs. A difference is significant only if its 95% interval excludes zero.")
ui.note("**Model choice.** Logistic Regression is the selected model: lowest validation cost under the pipeline's "
        "flat costs and the easiest to explain; the three models are statistically tied.")
