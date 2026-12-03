"""Explanations: which features drive the predictions (SHAP on the test set), how the two explained models compare,
and whether explanations match customers' stated churn reasons."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from churn.explain.common import SHAP_MODELS
from churn.explain.feature_groups import FEATURE_TO_GROUP
from churn.paths import SHAP_PLOTS_DIR
from components import data, state, ui
from components.fmt import pct
from components.theme import c, model_color, show

s = state.current()
ui.header("Explanations", "SHAP values on the test set: how much each feature pushed each customer's churn "
          "log-odds up or down. They explain the raw model output; calibration is monotone, so it does not change "
          "the rankings.")

if s.model in SHAP_MODELS:
    model = s.model
else:
    st.info("SHAP values are computed for Logistic Regression and XGBoost only. Pick one of them here.")
    model = st.radio("Model to explain", list(SHAP_MODELS), format_func=SHAP_MODELS.get, horizontal=True, key="ex_model")
vals = data.shap_values(model)
if vals is None:
    st.info("SHAP artifacts not found. Run the pipeline (Stage 6) first.")
    st.stop()
grouped = data.shap_values(model, grouped=True)
level = st.radio("Level", ["feature", "group"], horizontal=True, key="ex_level",
                 format_func={"feature": "Single features", "group": "Feature groups"}.get)

left, right = st.columns(2, gap="large")
if level == "feature":
    imp = vals.abs().mean().sort_values(ascending=False).head(15)[::-1]
    with left:
        st.subheader("Each customer's contributions")
        X_all = data.features("test")
        fig = go.Figure()
        rng = np.random.default_rng(0)
        for i, f in enumerate(imp.index):
            x = X_all[f]
            shade = x.rank(pct=True).to_numpy() if x.nunique() > 1 else np.full(len(x), 0.5)
            fig.add_scatter(x=vals[f], y=i + rng.uniform(-0.28, 0.28, len(x)), mode="markers", showlegend=False,
                            marker=dict(size=4, color=shade, colorscale=[[0, c("neutral_soft")], [1, c("ink")]],
                                        cmin=0, cmax=1, opacity=0.75,
                                        colorbar=dict(title=dict(text="Feature value", side="top"), tickvals=[0, 1],
                                                      ticktext=["low", "high"], orientation="h", len=0.5, thickness=8,
                                                      x=1, xanchor="right", y=1.02, yanchor="bottom")
                                        if i == len(imp) - 1 else None,
                                        showscale=i == len(imp) - 1),
                            customdata=x, hovertemplate=f"{f} = %{{customdata:g}}<br>SHAP %{{x:+.2f}}<extra></extra>")
        fig.add_vline(x=0, line=dict(color=c("muted"), width=1))
        fig.update_layout(xaxis=dict(title="SHAP value (log-odds)"),
                          yaxis=dict(tickvals=list(range(len(imp))), ticktext=list(imp.index), showgrid=False))
        show(fig, height=440)
        st.caption("One dot per test customer; darker = higher feature value.")
else:
    if grouped is None:
        st.info("Grouped SHAP not found. Run the pipeline first.")
        st.stop()
    imp = grouped.abs().mean().sort_values(ascending=True)
    with left:
        st.subheader("Each customer's group contributions")
        fig = go.Figure()
        for g in imp.index:
            fig.add_box(x=grouped[g], name=g, orientation="h", marker_color=model_color(model), boxpoints=False,
                        line=dict(width=1.5), hovertemplate=f"{g}<br>%{{x:.2f}}<extra></extra>")
        fig.add_vline(x=0, line=dict(color=c("muted"), width=1))
        fig.update_layout(showlegend=False, xaxis=dict(title="Summed SHAP (log-odds)"))
        show(fig, height=440)
        st.caption("Box = middle half of customers, whiskers = typical range.")
with right:
    st.subheader("Average size of the push")
    fig = go.Figure(go.Bar(x=imp.to_numpy(), y=imp.index, orientation="h", marker_color=model_color(model),
                           text=[f"{x:.3f}" for x in imp.to_numpy()], textposition="outside",
                           hovertemplate="%{y}<br>mean |SHAP| %{x:.3f}<extra></extra>"))
    fig.update_layout(xaxis=dict(title="Mean |SHAP| on test (log-odds)", range=[0, imp.max() * 1.2]))
    show(fig, height=440)

st.subheader("Dependence on one feature")
X = data.features("test")
features = list(vals.abs().mean().sort_values(ascending=False).index)
feat = st.selectbox("Feature", features, key="ex_feat",
                    format_func=lambda f: f"{f} ({FEATURE_TO_GROUP[f]})")
y, _ = data.arrays(model, "test")
fig = go.Figure()
for label, mask, color in (("Stayed", y == 0, c("neutral")), ("Churned", y == 1, c("accent"))):
    jitter = np.random.default_rng(0).uniform(-0.15, 0.15, mask.sum()) if X[feat].nunique() <= 3 else 0
    fig.add_scatter(x=X.loc[mask, feat] + jitter, y=vals.loc[mask, feat], mode="markers", name=label,
                    marker=dict(color=color, size=6, opacity=0.6),
                    hovertemplate=f"{feat} %{{x:.2f}}<br>SHAP %{{y:+.3f}}<extra>{label}</extra>")
fig.add_hline(y=0, line=dict(color=c("muted"), width=1))
fig.update_layout(xaxis=dict(title=f"{feat} (raw value)"), yaxis=dict(title="SHAP value (log-odds)"))
show(fig, height=360)

st.subheader("Do Logistic Regression and XGBoost agree?")
an = data.artifact_json("shap_analysis.json")
gr = data.artifact_json("shap_grouped.json")
if an:
    sp = an["ranks"]["spearman"]
    items = [{"label": "Single features, LR vs XGBoost", "value": f"{sp['lr_shap_vs_xgb_shap']['all_features']:.2f}",
              "context": "Spearman over all features", "accent": True}]
    if gr:
        items.append({"label": "Feature groups, LR vs XGBoost", "value": f"{gr['spearman']['group_level']:.2f}",
                      "context": f"{gr['spearman']['n_groups']} groups, p = {gr['spearman']['group_level_p']:.2f}"})
    items.append({"label": "LR SHAP vs LR coefficients", "value": f"{sp['lr_shap_vs_lr_coef']['all_features']:.2f}"})
    ui.cards(items)
    rank = pd.DataFrame(an["ranks"]["rows"]).rename(columns={
        "feature": "Feature", "lr_shap_rank": "LR SHAP", "xgb_shap_rank": "XGBoost SHAP",
        "lr_coef_rank": "LR coef.", "lr_coef": "LR coefficient"})
    tcol, ccol = st.columns([3, 2], gap="large")
    with tcol:
        narrow = st.column_config.NumberColumn(width="small")
        st.dataframe(rank[["Feature", "LR SHAP", "XGBoost SHAP", "LR coef."]],
                     hide_index=True, width="stretch", height=520,
                     column_config={"Feature": st.column_config.TextColumn(width="medium"), "LR SHAP": narrow,
                                    "XGBoost SHAP": narrow, "LR coef.": narrow})
        st.caption("Rank of each feature (1 = most important) by LR mean |SHAP|, XGBoost mean |SHAP| and LR "
                   "|coefficient|; top 15 by LR SHAP. The models agree more on which kinds of information matter "
                   "than on single features.")
    with ccol:
        coef = data.lr_coefficients()
        top = pd.concat([coef.nsmallest(10), coef.nlargest(10)]).sort_values()
        fig = go.Figure(go.Bar(x=top.to_numpy(), y=top.index, orientation="h",
                               marker_color=[c("accent") if v > 0 else model_color("logistic_regression") for v in top],
                               hovertemplate="%{y}<br>coefficient %{x:+.3f}<extra></extra>"))
        fig.add_vline(x=0, line=dict(color=c("muted"), width=1))
        fig.update_layout(title=dict(text="Logistic Regression coefficients", font=dict(size=14), x=0, xanchor="left"),
                          xaxis=dict(title="Log-odds per unit"), yaxis=dict(tickfont=dict(size=11)), showlegend=False)
        show(fig, height=520)
        st.caption("Top 10 that raise churn odds (amber) and top 10 that lower them. Continuous features are "
                   "standardised, binaries are 0/1, so sizes compare within each kind.")

st.subheader("Do explanations match stated churn reasons?")
if an:
    rs = an["reasons"]
    rows = []
    for m, name in SHAP_MODELS.items():
        pm = rs["models"][m]["permutation"]
        rows.append({"Model": name, "Category": "All explainable reasons", "Churners": pm["n"],
                     "Agreement": pct(pm["observed"]), "With shuffled reasons": pct(pm["perm_mean"]),
                     "p-value": f"{pm['p_value']:.2f}"})
        for cat, x in pm["per_category"].items():
            rows.append({"Model": name, "Category": cat, "Churners": x["n"], "Agreement": pct(x["observed"]),
                         "With shuffled reasons": pct(x["perm_mean"]), "p-value": f"{x['p_value']:.2f}"})
    beats = [SHAP_MODELS[m] for m in SHAP_MODELS if rs["models"][m]["permutation"]["p_value"] < 0.05]
    if beats:
        st.markdown(f"Agreement beats shuffled reasons for {', '.join(beats)} (p < 0.05); see the table.")
    else:
        st.markdown("**No.** For both models, agreement between a churner's top SHAP features and their stated reason "
                    "is no higher than with reasons shuffled at random, so this check finds nothing beyond chance.")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    n_comp = rs["category_counts"].get("competitor", 0)
    n_expl = sum(n for k, n in rs["category_counts"].items() if k != "other")
    ui.note(f"**A weak check, and a gap in the data.** The reason and feature categories are hand-made and reasons are "
            f"self-reported. {n_comp} of {n_expl} churners with an explainable reason ({pct(n_comp / n_expl)}) name a "
            "competitor; no feature describes competitor offers, so no model built on this data can explain them.")
