"""Budget targeting: the campaign can contact only K% of customers. Choose them by churn risk or by expected
profit, on calibrated probabilities and per-customer CLTV costs."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from churn.cost import core
from churn.cost.core import MODELS
from components import data, state, ui
from components.fmt import money, pct, prob
from components.theme import c, model_color, show

s = state.current()
ui.header("Budget targeting", f"{MODELS[s.model]}: with room for only K% of customers, who should get the offer?")
cm = s.cost_model("cltv")
notes = ["**Calibrated probabilities are always used here:** expected profit p x accept_rate x CLTV - c_offer needs "
         "honest probabilities."] if not s.calibrated else []
if s.cost_mode == "flat":
    notes.append("Budget targeting uses the per-customer CLTV model; the sidebar's CLTV settings apply.")
notes.append(f"**Assumptions:** c_offer = {money(cm.c_offer)} (offer_frac {s.offer_frac:.4f} of mean training CLTV) "
             f"and accept_rate = {s.accept_rate:g} are assumed; CLTV is IBM's score, not money.")
ui.note(" ".join(notes))

y, _ = data.arrays(s.model, "test")
_, p = data.arrays(s.model, "test", True)
v, ids = data.cltv("test")
n = len(y)
ctl = st.columns([2, 1])
K = ctl[0].slider("Budget K: share of test customers contacted (%)", 1, 50, 10, key="bud_k")
by = ctl[1].radio("Rank customers by", ["risk", "profit"], horizontal=True, key="bud_by",
                  format_func={"risk": "Churn risk", "profit": "Expected profit"}.get)
k = int(round(n * K / 100))

skip = cm.costs(y, np.zeros(n, bool), v)
gain = skip - cm.costs(y, np.ones(n, bool), v)                      # realised profit of contacting each customer
orders = {r: core.rank_order(p, r, v, cm) for r in ("risk", "profit")}
res = {}
for r in orders:
    contact = core.budget_contact(p, k, r, v, cm)
    res[r] = core.summarise(y, contact, cm.costs(y, contact, v), v, cm.retained_share())
    res[r]["profit"] = float(skip.sum()) - res[r]["total_cost"]
    res[r]["contact"] = contact
other = "profit" if by == "risk" else "risk"
ui.cards([{"label": "Customers contacted", "value": f"{k:,}", "context": f"{K}% of {n:,}"},
          {"label": "Profit vs contacting nobody", "value": money(res[by]["profit"]), "accent": True,
           "context": f"{res[by]['profit'] - res[other]['profit']:+,.0f} vs ranking by {'expected profit' if other == 'profit' else 'churn risk'}"},
          {"label": "Churners reached", "value": f"{res[by]['tp']:,}",
           "context": f"{res[by]['tp'] - res[other]['tp']:+,} vs the other ranking"},
          {"label": "Expected CLTV kept", "value": money(res[by]["cltv_saved"])}])

kmax = int(round(n * 0.5))
xs = np.arange(kmax + 1) / n * 100
fig = go.Figure()
for r, name, dash in (("risk", "By churn risk", "dot"), ("profit", "By expected profit", "solid")):
    prof = np.r_[0.0, np.cumsum(gain[orders[r]])][: kmax + 1]
    fig.add_scatter(x=xs, y=prof, mode="lines", name=name,
                    line=dict(color=model_color(s.model) if r == "profit" else c("muted"), dash=dash,
                              width=3 if r == by else 1.8),
                    hovertemplate=f"{name}<br>K %{{x:.1f}}%<br>profit %{{y:,.0f}}<extra></extra>")
fig.add_hline(y=0, line=dict(color=c("muted"), width=1))
fig.add_vline(x=K, line=dict(color=c("accent"), width=2.5))
fig.update_layout(xaxis=dict(title="Budget K (% of test customers contacted)"),
                  yaxis=dict(title="Profit vs contacting nobody", tickformat=","))
show(fig, height=380)
st.caption("Profit is realised on the test set for illustration; nothing is tuned on test. With equal budgets the offer "
           "cost cancels from the gap between the two rankings. The report has bootstrap intervals.")

left = right = st.container()  # stacked: the tables need the full width
with left:
    st.subheader(f"Selected customers ({k:,})")
    sel = orders[by][:k]
    table = pd.DataFrame({"Rank": np.arange(1, k + 1), "Customer": ids[sel], "Churn probability": np.round(p[sel], 2),
                          "CLTV": v[sel].round(0), "Expected profit of contacting": cm.contact_value(p[sel], v[sel]).round(0)})
    st.dataframe(table, hide_index=True, width="stretch", height=360,
                 column_config={"CLTV": st.column_config.NumberColumn(format="localized"),
                                "Expected profit of contacting": st.column_config.NumberColumn(format="localized")})
    st.download_button("Download the selection (CSV)", table.to_csv(index=False).encode(), width="content",
                       file_name=f"budget_{s.model}_{by}_K{K}.csv", mime="text/csv", icon=":material/download:")
with right:
    st.subheader("Who each ranking adds")
    X = data.features("test")
    groups = {"Profit ranking only": res["profit"]["contact"] & ~res["risk"]["contact"],
              "Risk ranking only": res["risk"]["contact"] & ~res["profit"]["contact"],
              "Both": res["profit"]["contact"] & res["risk"]["contact"]}
    rows = [{"Group": g, "Customers": int(m.sum()),
             "Mean CLTV": money(v[m].mean()) if m.any() else "–",
             "Mean churn probability": prob(p[m].mean()) if m.any() else "–",
             "Churned": pct(y[m].mean()) if m.any() else "–",
             "Month-to-month": pct(X.loc[m, "Contract_Month_to_month"].mean()) if m.any() else "–"}
            for g, m in groups.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("'Churned' is the realised test outcome, shown for context only.")
