"""Shared Plotly template and colours. Every chart goes through show(), so fonts, gridlines, hover labels and the
fixed colour per model are the same everywhere, in light and dark mode.

Model colours (blue, magenta, green) passed the colour-blind check of the dataviz palette validator in both modes
(all pairs); every model also has its own marker symbol and line dash. Amber is reserved for risk, cost and the
decision threshold.
"""
import plotly.graph_objects as go
import streamlit as st

FONT = "IBM Plex Sans, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"
PALETTE = {
    "light": {"paper": "#F6F4EF", "card": "#FCFBF8", "ink": "#1E1D1A", "muted": "#615D55", "border": "#DCD6CA",
              "grid": "#E6E1D7", "accent": "#B86E00", "accent_text": "#8A5300", "accent_soft": "rgba(184,110,0,0.12)", "accent_mid": "rgba(184,110,0,0.45)",
              "neutral": "#8C877C", "neutral_soft": "#CFC9BC"},
    "dark": {"paper": "#171614", "card": "#1F1D1A", "ink": "#EDE9E1", "muted": "#A49E92", "border": "#38342E",
             "grid": "#2C2925", "accent": "#E2A03F", "accent_text": "#E9B566", "accent_soft": "rgba(226,160,63,0.16)", "accent_mid": "rgba(226,160,63,0.5)",
             "neutral": "#8F897D", "neutral_soft": "#4A463F"},
}
MODEL_COLORS = {
    "light": {"logistic_regression": "#2a78d6", "mlp": "#d4588f", "xgboost": "#3b8a2e"},
    "dark": {"logistic_regression": "#3987e5", "mlp": "#d55181", "xgboost": "#5aa33f"},
}
MODEL_SYMBOL = {"logistic_regression": "circle", "mlp": "square", "xgboost": "diamond"}
MODEL_DASH = {"logistic_regression": "solid", "mlp": "dash", "xgboost": "dot"}


def mode():
    """'light' or 'dark', following the theme the viewer has selected."""
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:  # noqa: BLE001  (bare mode / tests)
        return "light"


def c(name):
    return PALETTE[mode()][name]


def model_color(model):
    return MODEL_COLORS[mode()][model]


def template():
    p = PALETTE[mode()]
    axis = dict(gridcolor=p["grid"], zeroline=False, showline=True, linecolor=p["border"], ticks="", automargin=True,
                title=dict(font=dict(size=13, color=p["muted"])), tickfont=dict(color=p["muted"]))
    return go.layout.Template(data=dict(bar=[go.Bar(cliponaxis=False)]), layout=dict(
        font=dict(family=FONT, size=13, color=p["ink"]),
        paper_bgcolor=p["paper"], plot_bgcolor=p["paper"],
        colorway=list(MODEL_COLORS[mode()].values()) + [p["accent"], p["neutral"]],
        xaxis=axis, yaxis=axis,
        hoverlabel=dict(bgcolor=p["card"], bordercolor=p["border"], font=dict(family=FONT, color=p["ink"], size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None,
                    font=dict(color=p["ink"])),
        margin=dict(l=12, r=16, t=40, b=12, pad=4), hovermode="closest",
    ))


def show(fig, height=380, key=None):
    p = PALETTE[mode()]
    # backgrounds set on the figure as well: the browser does not always take them from the template
    fig.update_layout(template=template(), height=height, paper_bgcolor=p["paper"], plot_bgcolor=p["paper"])
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displaylogo": False, "displayModeBar": False})
