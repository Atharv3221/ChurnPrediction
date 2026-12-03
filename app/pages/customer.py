"""Customer view: one test customer, the decision the current settings make for them, and why."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from churn.cost.core import MODELS
from churn.explain.common import SHAP_MODELS
from components import data, decisions, state, ui
from components.fmt import money, prob, signed
from components.theme import c, model_color, show

s = state.current()
ui.header("Customer view", f"{MODELS[s.model]}: one test customer at a time, the decision the sidebar settings make "
          "for them, and what drove their score.")

y, p = data.arrays(s.model, "test", s.calibrated)
_, p_cal = data.arrays(s.model, "test", True)
v, ids = data.cltv("test")
t, _ = decisions.swept_threshold(s)
contact = p >= t
cm_cltv = s.cost_model("cltv")
ev = cm_cltv.contact_value(p_cal, v)

FILTERS = {
    "all": ("All test customers", np.ones(len(y), bool)),
    "top_risk": ("Highest churn risk", None),
    "top_value": ("Highest expected value of contacting", None),
    "missed": ("Missed churners (churned, not contacted)", (y == 1) & ~contact),
    "caught": ("Caught churners (churned, contacted)", (y == 1) & contact),
    "flagged": ("Contacted but stayed", (y == 0) & contact),
}
f1, f2 = st.columns([1, 2])
which = f1.selectbox("Show", list(FILTERS), format_func=lambda k: FILTERS[k][0], key="cv_filter")
if which == "top_risk":
    rows = np.argsort(-p, kind="mergesort")[:50]
elif which == "top_value":
    rows = np.argsort(-ev, kind="mergesort")[:50]
else:
    rows = np.flatnonzero(FILTERS[which][1])
search = f2.text_input("Or search by customer ID", key="cv_search", placeholder="e.g. " + str(ids[0])).strip()
if search:
    hit = np.flatnonzero(pd.Series(ids).str.upper() == search.upper())
    if hit.size == 0:
        st.warning(f"No test customer with ID {search}. IDs look like {ids[0]}; only test customers are shown.")
        st.stop()
    row = int(hit[0])
else:
    if rows.size == 0:
        st.info("No customers in this group at the current settings. Pick another group.")
        st.stop()
    row = st.selectbox(f"Customer ({rows.size:,} in this group)", rows.tolist(), key="cv_row",
                       format_func=lambda r: f"{ids[r]}   p {prob(p[r])}   CLTV {money(v[r])}")
row = int(row)

decide = "Contact" if contact[row] else "Leave alone"
gauge = go.Figure(go.Indicator(
    mode="gauge+number", value=float(p[row]), number=dict(valueformat=".2f", font=dict(size=40)),
    gauge=dict(axis=dict(range=[0, 1], tickvals=[0, 0.25, 0.5, 0.75, 1], ticktext=["0", "0.25", "0.5", "0.75", "1"]),
               bar=dict(color=c("ink"), thickness=0.28),
               bgcolor="rgba(0,0,0,0)", borderwidth=0,
               steps=[dict(range=[0, t], color=c("card")), dict(range=[t, 1], color=c("accent_soft"))],
               threshold=dict(line=dict(color=c("accent"), width=4), thickness=0.9, value=t))))
gauge.update_layout(margin=dict(l=36, r=36, t=30, b=0))
left, right = st.columns([2, 3], gap="large")
with left:
    show(gauge, height=230)
    st.caption(f"Churn probability{' (calibrated)' if s.calibrated else ''}; the amber mark is the selected threshold.")
with right:
    ui.cards([{"label": "Decision", "value": decide, "accent": contact[row],
               "context": f"p {prob(p[row])} {'≥' if contact[row] else '<'} threshold {prob(t)}"},
              {"label": "CLTV", "value": money(v[row])},
              {"label": "Personal Bayes threshold", "value": prob(cm_cltv.bayes_threshold(v[row:row + 1])[0]),
               "context": "c_offer / (accept_rate x CLTV)"},
              {"label": "Expected value of contacting", "value": signed(ev[row]),
               "context": "p x accept_rate x CLTV - c_offer"}])
    st.markdown(f"The selected threshold ({prob(t)}) is the one with the lowest validation cost under "
                f"{s.cost_model().label()}. This customer's score is {'above' if contact[row] else 'below'} it, so the "
                f"rule says **{decide.lower()}**. The per-customer view (calibrated probability {prob(p_cal[row])} "
                f"against their own break-even {prob(cm_cltv.bayes_threshold(v[row:row + 1])[0])}) says "
                f"**{'contact' if ev[row] > 0 else 'leave alone'}**.")
    ui.note(f"**Assumptions:** CLTV is IBM's score; c_offer {money(cm_cltv.c_offer)} and accept_rate "
            f"{s.accept_rate:g} are assumed.")

st.subheader("What drove this score")
explain = s.model if s.model in SHAP_MODELS else None
if explain is None:
    st.info("SHAP values exist for Logistic Regression and XGBoost only. Select one of them in the sidebar.")
else:
    vals = data.shap_values(explain)
    meta = data.artifact_json(f"shap_{explain}_meta.json")
    X = data.features("test")
    sv = vals.iloc[row]
    top = sv.reindex(sv.abs().sort_values(ascending=False).index)[:10]
    rest = float(sv.sum() - top.sum())
    labels = [f"{f} = {X.loc[row, f]:g}" for f in top.index] + [f"{len(sv) - len(top)} other features"]
    fig = go.Figure(go.Waterfall(
        orientation="h", base=meta["base_value"], measure=["relative"] * (len(top) + 1),
        y=labels[::-1], x=list(np.r_[top.to_numpy(), rest])[::-1],
        increasing=dict(marker=dict(color=c("accent"))), decreasing=dict(marker=dict(color=model_color(explain))),
        connector=dict(line=dict(color=c("border"), width=1)),
        text=[f"{x:+.2f}" for x in np.r_[top.to_numpy(), rest]][::-1], textposition="outside",
        hovertemplate="%{y}<br>%{x:+.3f}<extra></extra>"))
    fig.add_vline(x=meta["base_value"], line=dict(color=c("muted"), dash="dot", width=1))
    fig.update_layout(xaxis=dict(title=f"Log-odds (average customer {meta['base_value']:.2f}, this customer "
                                       f"{meta['base_value'] + sv.sum():.2f})"), showlegend=False)
    show(fig, height=440)
    st.caption(f"{MODELS[explain]} SHAP values on the raw (uncalibrated) log-odds; amber pushes towards churn, "
               "the model colour away from it. Feature values are unscaled.")

reason = data.churn_reasons().get(ids[row])
if st.toggle("Show the stated churn reason (reveals whether this customer churned)", key="cv_reason"):
    if isinstance(reason, str):
        st.markdown(f"This customer churned. Stated reason: **{reason}**.")
    else:
        st.markdown("This customer did not churn, so there is no stated reason.")
    st.caption("Self-reported; used only to check explanations, never as a model input.")
