"""Overview: what the project does, where the current settings draw the line, and the main findings."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from churn.cost.core import MODELS
from components import data, decisions, state, ui
from components.fmt import money, pct, prob
from components.theme import c, show

s = state.current()
ui.header("Churn decisions",
          "Which customers should get a retention offer? Three models score every customer's churn risk on the IBM "
          "Telco data; a cost model turns those scores into a decision. Everything below follows the settings in "
          "the sidebar and is recomputed from the saved test-set probabilities.")

sel = decisions.selected(s)
_, p = data.arrays(s.model, "test", s.calibrated)
y, _ = data.arrays(s.model, "test")
t = sel["threshold"]

# The decision line: every test customer on the churn-risk axis, the threshold, and who gets contacted.
bins = np.linspace(0, 1, 41)
fig = go.Figure()
for label, mask, color in (("Stayed", y == 0, c("neutral_soft")), ("Churned", y == 1, c("ink"))):
    counts, edges = np.histogram(p[mask], bins=bins)
    fig.add_bar(x=(edges[:-1] + edges[1:]) / 2, y=counts, width=0.024, name=label, marker_color=color,
                hovertemplate=f"{label}<br>p %{{x:.2f}}<br>%{{y}} customers<extra></extra>")
fig.add_vrect(x0=t, x1=1, fillcolor=c("accent_soft"), line_width=0, layer="below")
fig.add_vline(x=t, line=dict(color=c("accent"), width=3))
fig.add_annotation(x=t, y=1, yref="paper", text=f"contact from p = {prob(t)}", showarrow=False, xanchor="left",
                   xshift=6, yshift=-4, font=dict(color=c("accent_text"), size=13))
fig.update_layout(barmode="stack", bargap=0.08,
                  xaxis=dict(title="Churn probability" + (" (calibrated)" if s.calibrated else ""), range=[0, 1]),
                  yaxis=dict(title="Test customers"))
show(fig, height=330)
st.caption(f"{MODELS[s.model]}, {len(y):,} test customers. The shaded side is who the selected threshold contacts.")

ui.cards([
    {"label": "Selected threshold", "value": prob(t), "accent": True, "context": "lowest validation cost"},
    {"label": "Test cost", "value": money(sel["total_cost"]), "context": s.cost_model().label()},
    {"label": "Saving vs contacting nobody", "value": money(sel["saving_vs_nobody"]),
     "context": f"{pct(sel['saving_vs_nobody'] / sel['nobody_cost'])} lower cost"},
    {"label": "Churners caught (recall)", "value": pct(sel["recall"]), "context": f"{sel['tp']} of {sel['tp'] + sel['fn']}"},
    {"label": "Customers contacted", "value": f"{sel['n_contacted']:,}", "context": f"of {len(y):,}"},
])
if s.cost_mode == "flat":
    ui.note("**Flat costs are placeholders.** C_FN and C_FP are not business figures; the ranking of policies is "
            "the transferable result.")
else:
    ui.note("**Per-customer costs rest on assumptions.** CLTV is IBM's lifetime-value score, not money; the offer "
            "cost and the acceptance rate are assumed.")

st.subheader("How it works")
n_customers = len(data.raw_data())
n_features = data.features("test").shape[1]
ui.flow([("Data and EDA", f"{n_customers:,} customers; missing charges handled"),
         ("Features and split", f"{n_features} features; stratified 70/15/15"),
         ("Models", "LR, MLP, XGBoost with class weights"),
         ("Cost thresholds", "minimum cost on validation, test scored once"),
         ("Per-customer costs", "CLTV, calibration, budget targeting"),
         ("Explanations", "SHAP for LR and XGBoost")])

st.subheader("Main findings")
cmp = data.md_table("cost_comparison.md", "Are the differences real?")
cal = data.artifact_json("calibration.json")
stab = data.artifact_json("threshold_stability.json")
rules = data.artifact_json("decision_rules_cltv.json")
bud = data.artifact_json("budget_targeting.json")
shp = data.artifact_json("shap_analysis.json")

findings = []
if cmp is not None:
    sig = (cmp["Significant"] == "True").sum()
    findings.append(("pages/models.py", f"The three models are statistically tied on cost: {sig} of {len(cmp)} "
                     "pairwise bootstrap intervals exclude zero."))
if cal:
    rows = [r for k in cal["models"] for m in ("platt", "isotonic") for r in cal["models"][k]["ratios"][m]]
    ok = sum(r["within_noise"] for r in rows)
    findings.append(("pages/calibration.py", f"After calibration, the textbook threshold C_FP/(C_FP+C_FN) costs the "
                     f"same as the swept one within bootstrap noise in {ok} of {len(rows)} model and cost-ratio cases."))
if stab:
    sds = [r["threshold"]["std"] for r in stab["rows"] if r["method"] == "uncalibrated_swept"]
    findings.append(("pages/calibration.py", f"Swept thresholds move with the validation sample (standard deviation "
                     f"{min(sds):.2f} to {max(sds):.2f}); the textbook threshold does not move at all."))
if rules:
    sig = sum(rules["models"][k]["bootstrap"]["a_vs_b_calibrated"]["significant"] for k in rules["models"])
    lead = ("At the default assumptions, per-customer CLTV costs make no significant difference for any model"
            if sig == 0 else f"Per-customer CLTV costs make a significant difference for {sig} of "
            f"{len(rules['models'])} models at the default assumptions")
    findings.append(("pages/sensitivity.py", lead + "; they matter only where part of the customer base is worth an "
                     "offer."))
if bud:
    first = bud["settings"][0]
    rows = [r for k in bud["budget"] for r in bud["budget"][k][first]["rows"]]
    better = sum(r["bootstrap_profit_minus_risk"]["observed"] > 0 for r in rows)
    sig = sum(r["bootstrap_profit_minus_risk"]["significant"] for r in rows)
    findings.append(("pages/budget.py", f"With a fixed budget, ranking by expected profit beats ranking by risk in "
                     f"{better} of {len(rows)} cases ({sig} significant)."))
if shp:
    pv = [shp["reasons"]["models"][k]["permutation"]["p_value"] for k in shp["reasons"]["models"]]
    findings.append(("pages/explanations.py", f"SHAP explanations do not match customers' stated churn reasons better "
                     f"than shuffled reasons (p = {min(pv):.2f} at best)."))
for page, text in findings:
    st.page_link(page, label=text, icon=":material/arrow_outward:")
