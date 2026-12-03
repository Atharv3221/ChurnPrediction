"""Data: churn rate by feature and distributions by churn, for a filtered customer segment (data/raw/data.csv)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import data, ui
from components.fmt import pct
from components.theme import c, show

raw = data.raw_data().copy()
ui.header("Data", f"The {len(raw):,} customers of the IBM Telco dataset. Narrow the segment with the filters; both "
          "charts follow.")

raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce").fillna(0.0)
raw["Churned"] = raw["Churn"].eq("Yes")

with st.container(border=True):
    f = st.columns(4)
    contract = f[0].multiselect("Contract", sorted(raw.Contract.unique()), key="d_contract")
    internet = f[1].multiselect("Internet service", sorted(raw.InternetService.unique()), key="d_internet")
    payment = f[2].multiselect("Payment method", sorted(raw.PaymentMethod.unique()), key="d_payment")
    tmin, tmax = int(raw.tenure.min()), int(raw.tenure.max())
    tenure = f[3].slider("Tenure (months)", tmin, tmax, (tmin, tmax), key="d_tenure")

seg = raw[raw.tenure.between(*tenure)]
for col, chosen in (("Contract", contract), ("InternetService", internet), ("PaymentMethod", payment)):
    if chosen:
        seg = seg[seg[col].isin(chosen)]

ui.cards([{"label": "Customers in segment", "value": f"{len(seg):,}", "context": f"of {len(raw):,}"},
          {"label": "Churn rate in segment", "value": pct(seg.Churned.mean()) if len(seg) else "–", "accent": True,
           "context": f"overall {pct(raw.Churned.mean())}"}])
if seg.empty:
    st.info("No customers match these filters. Clear one of them to see the charts.")
    st.stop()

left, right = st.columns(2, gap="large")
categorical = [col for col in raw.columns if not pd.api.types.is_numeric_dtype(raw[col])
               and col not in ("customerID", "Churn", "Churned")] + ["SeniorCitizen"]
with left:
    st.subheader("Churn rate by feature")
    feat = st.selectbox("Feature", categorical, index=categorical.index("Contract"), key="d_feat")
    rates = seg.groupby(feat)["Churned"].agg(["mean", "size"]).reset_index().sort_values("mean")
    fig = go.Figure(go.Bar(x=rates["mean"], y=rates[feat].astype(str), orientation="h", marker_color=c("accent"),
                           customdata=rates["size"], text=[pct(v) for v in rates["mean"]], textposition="outside",
                           hovertemplate="%{y}<br>churn rate %{x:.1%}<br>%{customdata:,} customers<extra></extra>"))
    fig.add_vline(x=raw.Churned.mean(), line=dict(color=c("muted"), dash="dot"))
    fig.update_layout(xaxis=dict(title="Churn rate", tickformat=".0%", range=[0, max(rates["mean"].max() * 1.25, 0.1)]),
                      yaxis=dict(title=None), showlegend=False)
    show(fig, height=80 + 46 * len(rates))
    st.caption("Dotted line: churn rate of all customers.")
with right:
    st.subheader("Distribution by churn")
    num = st.selectbox("Measure", ["tenure", "MonthlyCharges", "TotalCharges"], key="d_num")
    edges = np.histogram_bin_edges(raw[num], bins=30)
    fig = go.Figure()
    for label, mask, color in (("Stayed", ~seg.Churned, c("neutral")), ("Churned", seg.Churned, c("accent"))):
        fig.add_histogram(x=seg.loc[mask, num], name=label, marker_color=color, opacity=0.75,
                          xbins=dict(start=edges[0], end=edges[-1], size=edges[1] - edges[0]),
                          histnorm="percent", hovertemplate=f"{label}<br>%{{x}}<br>%{{y:.1f}}% of group<extra></extra>")
    fig.update_layout(barmode="overlay", xaxis=dict(title=num), yaxis=dict(title="% of group"))
    show(fig, height=380)
    st.caption("Each group is normalised to 100%, so the shapes compare even though churners are the minority.")
