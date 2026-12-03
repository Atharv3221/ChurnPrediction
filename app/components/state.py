"""Global settings in the sidebar, kept in st.session_state and applied on every page."""
from dataclasses import dataclass

import streamlit as st

from churn.cost import core
from churn.cost.core import MODELS
from components.data import mean_train_cltv

KEYS = ("model", "cost_mode", "c_fn", "c_fp", "offer_frac", "accept_rate", "calibrated")


def defaults():
    """Pipeline defaults: flat C_FN 500 / C_FP 100, CLTV c_offer 100 (as offer_frac) and accept_rate 0.3."""
    return {"model": "logistic_regression", "cost_mode": "flat", "c_fn": 500, "c_fp": 100,
            "offer_frac": round(100 / mean_train_cltv(), 6), "accept_rate": 0.3, "calibrated": False}


def cfg(key):
    """Session-state key that stores a setting. Kept apart from the widget key: Streamlit removes widget-bound keys
    when the page changes, so the settings would otherwise reset on every page switch."""
    return f"cfg_{key}"


def _widget(key):
    return f"w_{key}"


def init():
    for k, v in defaults().items():
        st.session_state.setdefault(cfg(k), v)
        st.session_state.setdefault(_widget(k), st.session_state[cfg(k)])


def reset():
    for k, v in defaults().items():
        st.session_state[cfg(k)] = v
        st.session_state[_widget(k)] = v


def _sync(key):
    st.session_state[cfg(key)] = st.session_state[_widget(key)]


def _bind(key):
    """Widget kwargs for a setting: its own key, refilled from the stored setting, and a callback that saves changes."""
    st.session_state.setdefault(_widget(key), st.session_state[cfg(key)])
    return {"key": _widget(key), "on_change": _sync, "args": (key,)}


@dataclass(frozen=True)
class Settings:
    model: str
    cost_mode: str
    c_fn: float
    c_fp: float
    offer_frac: float
    accept_rate: float
    calibrated: bool

    @property
    def c_offer(self):
        return core.offer_from_frac(self.offer_frac, mean_train_cltv())

    def cost_model(self, mode=None):
        mode = mode or self.cost_mode
        return core.CostModel(mode, c_fn=float(self.c_fn), c_fp=float(self.c_fp), c_offer=self.c_offer,
                              accept_rate=float(self.accept_rate))

    def is_default(self):
        d = defaults()
        return all(getattr(self, k) == d[k] for k in KEYS)


def current():
    return Settings(**{k: st.session_state[cfg(k)] for k in KEYS})


def sidebar(locked_calibrated=None):
    """Render the global controls. Widgets are bound to session_state keys, so they persist across pages.

    locked_calibrated: a one-line reason when the current page always uses calibrated probabilities; the toggle is
    then shown switched on and greyed out, and the stored setting is left unchanged for the other pages.
    """
    with st.sidebar:
        st.markdown("**Settings for every page**")
        st.selectbox("Model", list(MODELS), format_func=MODELS.get, **_bind("model"))
        st.radio("Cost model", ["flat", "cltv"], horizontal=True, **_bind("cost_mode"),
                 format_func={"flat": "Flat costs", "cltv": "Per-customer CLTV"}.get,
                 help="Flat: every missed churner costs C_FN and every unneeded offer C_FP. Per-customer: a missed "
                      "churner costs their CLTV; an offer costs c_offer and keeps a contacted churner with "
                      "probability accept_rate.")
        if st.session_state[cfg("cost_mode")] == "flat":
            st.slider("C_FN, cost of a missed churner", 50, 5000, step=50, **_bind("c_fn"))
            st.slider("C_FP, cost of an unneeded offer", 10, 2000, step=10, **_bind("c_fp"))
        else:
            st.number_input("offer_frac, offer cost as a share of mean CLTV", 0.001, 1.0, step=0.005, format="%.4f",
                            **_bind("offer_frac"), help="c_offer = offer_frac x mean training-set CLTV. The default "
                                                   "equals the pipeline default c_offer = 100.")
            st.slider("accept_rate, share of contacted churners who stay", 0.05, 1.0, step=0.05, **_bind("accept_rate"))
            st.caption(f"c_offer = {current().c_offer:,.2f}")
        if locked_calibrated:
            st.toggle("Use calibrated probabilities", value=True, disabled=True, key="w_calibrated_locked")
            st.caption(locked_calibrated)
        else:
            st.toggle("Use calibrated probabilities", **_bind("calibrated"),
                      help="Platt or isotonic calibration fitted on out-of-fold training predictions "
                           "(artifacts/<model>_probs_calibrated.csv).")
        st.button("Reset to defaults", on_click=reset, width="stretch")
        st.caption("Read-only: results are recomputed from saved probabilities. Nothing is retrained.")
    return current()
