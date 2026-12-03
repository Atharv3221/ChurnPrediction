"""Cost explorer: move the threshold and watch validation cost, the test confusion matrix and the comparison with
contacting nobody or everyone respond."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from churn.cost.core import MODELS
from components import data, decisions, state, ui
from components.fmt import money, pct, prob
from components.theme import c, model_color, show

s = state.current()
ui.header("Cost explorer", f"{MODELS[s.model]}: how cost changes with the decision threshold. The model and the "
          "costs come from the sidebar.")

t_swept, val_cost = decisions.swept_threshold(s)
t_book = decisions.textbook_threshold(s)
follow = st.toggle("Follow the threshold swept on validation", value=True, key="ce_follow")
t = st.slider("Decision threshold: contact customers with churn probability at or above it", 0.01, 0.99,
              float(t_swept), 0.01, disabled=follow, key="ce_t")
if follow:
    t = t_swept

curve = decisions.curve(s, "val")
fig = go.Figure()
fig.add_scatter(x=curve.threshold, y=curve.cost, mode="lines", name="Validation cost",
                line=dict(color=model_color(s.model), width=2.5), customdata=np.c_[curve.fn, curve.fp],
                hovertemplate="threshold %{x:.2f}<br>cost %{y:,.0f}<br>missed %{customdata[0]}, "
                              "unneeded offers %{customdata[1]}<extra></extra>")
fig.add_scatter(x=[t_swept], y=[val_cost], mode="markers", name=f"Swept on validation ({prob(t_swept)})",
                marker=dict(color=model_color(s.model), size=12, symbol="diamond", line=dict(color=c("paper"), width=2)))
if t_book is not None:
    fig.add_vline(x=t_book, line=dict(color=c("muted"), dash="dot", width=1.5))
    fig.add_annotation(x=t_book, y=1, yref="paper", text=f"textbook {prob(t_book)}", showarrow=False,
                       xanchor="left", xshift=4, font=dict(color=c("muted"), size=12))
fig.add_vline(x=t, line=dict(color=c("accent"), width=3))
fig.add_annotation(x=t, y=0.92, yref="paper", text=f"current {prob(t)}", showarrow=False, xanchor="left", xshift=4,
                   font=dict(color=c("accent_text"), size=13))
fig.update_layout(xaxis=dict(title="Decision threshold", range=[0, 1]),
                  yaxis=dict(title="Total cost on validation", tickformat=",", rangemode="tozero"))
show(fig, height=400)
if t_book is None:
    st.caption("Per-customer costs have no single textbook threshold: each customer's Bayes threshold is "
               "c_offer / (accept_rate x CLTV). See the Customer view.")
elif not s.calibrated:
    st.caption("The textbook threshold assumes calibrated probabilities; switch them on in the sidebar to compare fairly.")

r = decisions.at_threshold(s, t)
ui.cards([
    {"label": "Test cost", "value": money(r["total_cost"]), "accent": True},
    {"label": "Saving vs contacting nobody", "value": money(r["saving_vs_nobody"]),
     "context": f"{pct(r['saving_vs_nobody'] / r['nobody_cost'])} lower cost"},
    {"label": "Saving vs contacting everyone", "value": money(r["saving_vs_everyone"])},
    {"label": "Recall", "value": pct(r["recall"]), "context": f"precision {pct(r['precision'])}"},
    {"label": "Customers contacted", "value": f"{r['n_contacted']:,}"},
])

left = right = st.container()  # stacked: both stay readable on narrow screens
with left:
    st.subheader("Test confusion matrix")
    z = [[r["tn"], r["fp"]], [r["fn"], r["tp"]]]
    labels = [["Left alone, stayed", "Contacted, stayed"], ["Left alone, churned", "Contacted, churned"]]
    cm = go.Figure(go.Heatmap(z=z, x=["Not contacted", "Contacted"], y=["Stayed", "Churned"], showscale=False,
                              colorscale=[[0, c("card")], [1, c("accent_mid")]],
                              text=[[f"{labels[i][j]}<br><b>{z[i][j]:,}</b>" for j in range(2)] for i in range(2)],
                              texttemplate="%{text}", hoverinfo="skip", xgap=3, ygap=3))
    cm.update_layout(xaxis=dict(title="Decision", side="top", showline=False),
                     yaxis=dict(title="Outcome", autorange="reversed", showline=False))
    show(cm, height=280)
with right:
    st.subheader("Against simple policies")
    pol = [("Contact nobody", r["nobody_cost"], c("neutral")), ("Contact everyone", r["everyone_cost"], c("neutral")),
           (f"Threshold {prob(t)}", r["total_cost"], c("accent"))]
    bar = go.Figure(go.Bar(x=[v for _, v, _ in pol], y=[n for n, _, _ in pol], orientation="h",
                           marker_color=[col for *_, col in pol], text=[money(v) for _, v, _ in pol],
                           textposition="outside", hovertemplate="%{y}<br>%{x:,.0f}<extra></extra>"))
    bar.update_layout(xaxis=dict(title="Total cost on test", tickformat=",",
                                 range=[0, max(v for _, v, _ in pol) * 1.18]), yaxis=dict(autorange="reversed"))
    show(bar, height=300)

if s.cost_mode == "flat":
    ui.note("**Flat costs are placeholders.** The threshold is swept on validation; test numbers are for reporting.")
else:
    ui.note("**Per-customer costs rest on assumptions:** CLTV is IBM's score, and the offer cost and acceptance "
            "rate are assumed. The threshold is swept on validation with these costs.")
