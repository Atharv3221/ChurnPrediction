"""Sensitivity: how the decision moves with the cost ratio (flat costs), and where per-customer CLTV costs make a
significant difference (cost-setting grid from the pipeline)."""
from dataclasses import replace

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from churn.cost import core
from churn.cost.core import MODELS
from components import data, decisions, state, ui
from components.fmt import money, pct, prob
from components.theme import MODEL_DASH, c, model_color, show

s = state.current()
ui.header("Sensitivity", "How much does the decision depend on the costs? First the cost ratio under flat costs, "
          "then a grid of per-customer cost settings.")

st.subheader("Cost ratio")
ratio = st.slider("C_FN / C_FP: how many unneeded offers one missed churner is worth", 1.0, 20.0,
                  float(min(max(s.c_fn / s.c_fp, 1.0), 20.0)), 0.5, key="sens_ratio")
flat = replace(s, cost_mode="flat", c_fn=ratio * s.c_fp)
sel = decisions.selected(flat)
ui.cards([{"label": "Threshold chosen on validation", "value": prob(sel["threshold"]), "accent": True,
           "context": f"textbook {prob(decisions.textbook_threshold(flat))}"},
          {"label": "Test cost", "value": money(sel["total_cost"]), "context": f"C_FN {money(ratio * s.c_fp)}, C_FP {money(s.c_fp)}"},
          {"label": "Recall", "value": pct(sel["recall"])},
          {"label": "Customers contacted", "value": f"{sel['n_contacted']:,}"}])

fig = go.Figure()
grid = np.arange(1, 20.5, 0.5)
for key, name in MODELS.items():
    ts = decisions.ratio_thresholds(key, s.calibrated, float(s.c_fp), tuple(grid))
    fig.add_scatter(x=grid, y=ts, mode="lines", name=name, line=dict(color=model_color(key), dash=MODEL_DASH[key],
                    width=3 if key == s.model else 1.6, shape="hv"),
                    hovertemplate=f"{name}<br>ratio %{{x:g}}<br>threshold %{{y:.2f}}<extra></extra>")
fig.add_scatter(x=grid, y=s.c_fp / (s.c_fp + grid * s.c_fp), mode="lines", name="Textbook C_FP/(C_FP+C_FN)",
                line=dict(color=c("muted"), dash="dot", width=1.5))
fig.add_vline(x=ratio, line=dict(color=c("accent"), width=2.5))
fig.update_layout(xaxis=dict(title="C_FN / C_FP"), yaxis=dict(title="Threshold chosen on validation", range=[0, 1]))
show(fig, height=360)
st.caption(f"{'Calibrated' if s.calibrated else 'Uncalibrated'} probabilities. Thresholds are re-swept on "
           "validation at every ratio. With calibrated probabilities the swept curves track the textbook line.")
ui.note("**Flat costs are placeholders.** The ratio, not the absolute values, decides the threshold.")

st.subheader("Where do per-customer costs matter?")
bud = data.artifact_json("budget_targeting.json")
if bud is None:
    st.info("artifacts/budget_targeting.json not found. Run the pipeline first.")
    st.stop()
key = s.model
cells = bud["regimes"][key]
fr, ar = bud["offer_fracs"], bud["accept_rates"]
z = np.array([[cells[f"{f:g}|{a:g}"]["bootstrap"]["observed"] for a in ar] for f in fr])
sig = np.array([[cells[f"{f:g}|{a:g}"]["bootstrap"]["significant"] for a in ar] for f in fr])
be = np.array([[f / a for a in ar] for f in fr])
all_sig_be = [cl["offer_frac"] / cl["accept_rate"] for k in bud["regimes"] for cl in bud["regimes"][k].values()
              if cl["bootstrap"]["significant"]]
lo, hi = (min(all_sig_be), max(all_sig_be)) if all_sig_be else (None, None)
vmax = float(np.abs(z).max()) or 1.0
# diverging scale: amber = global threshold cheaper, blue = per-customer rule cheaper, neutral midpoint
heat = go.Figure(go.Heatmap(
    z=z, x=[f"{a:g}" for a in ar], y=[f"{f:g} ({core.offer_from_frac(f, bud['mean_train_cltv']):,.0f})" for f in fr],
    zmin=-vmax, zmax=vmax, colorscale=[[0, c("accent")], [0.5, c("card")], [1, model_color("logistic_regression")]],
    text=[[f"{z[i, j]:+,.0f}{' *' if sig[i, j] else ''}<br>break-even {be[i, j]:.2f}" for j in range(len(ar))]
          for i in range(len(fr))], texttemplate="%{text}", xgap=3, ygap=3,
    colorbar=dict(title="(a) - (b)", tickformat=","),
    hovertemplate="accept_rate %{x}<br>offer_frac %{y}<br>(a) - (b) %{z:+,.0f}<extra></extra>"))
for i in range(len(fr)):
    for j in range(len(ar)):
        if lo is not None and lo - 1e-9 <= be[i, j] <= hi + 1e-9:
            heat.add_shape(type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5,
                           line=dict(color=c("ink"), width=2.5 if sig[i, j] else 1, dash="solid" if sig[i, j] else "dot"))
heat.update_layout(xaxis=dict(title="accept_rate (assumed)", showline=False, type="category", showgrid=False),
                   yaxis=dict(title="offer_frac (c_offer)", showline=False, type="category", showgrid=False))
show(heat, height=420)
st.caption(f"{MODELS[key]}: test cost of (a) one global threshold minus (b) the per-customer Bayes rule on calibrated "
           f"probabilities; blue = per-customer rule cheaper, `*` = 95% bootstrap interval excludes zero. Outlined "
           + (f"cells have a break-even probability offer_frac / accept_rate between {lo:.2f} and {hi:.2f}, the range "
              "of every significant cell across the three models (solid outline = significant here)."
              if lo is not None else "cells: none are significant."))
ui.note("**Assumptions.** CLTV is IBM's score, not money; offer cost and acceptance rate are assumed. This grid is "
        "computed by the pipeline (budget_targeting.json) and does not follow the sidebar's CLTV values.")
