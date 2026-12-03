"""Thin wrappers around src/churn/cost/core.py for the current settings. No cost maths lives here: thresholds,
costs, rankings and summaries all come from core."""
import numpy as np
import pandas as pd
import streamlit as st

from churn.cost import core
from components.data import arrays, cltv


@st.cache_data(show_spinner=False)
def _curve(model, calibrated, split, mode, c_fn, c_fp, c_offer, accept_rate):
    cm = core.CostModel(mode, c_fn=c_fn, c_fp=c_fp, c_offer=c_offer, accept_rate=accept_rate)
    y, p = arrays(model, split, calibrated)
    v, _ = cltv(split)
    counts = pd.DataFrame(core.cost_curve(y, p, 0, 0), columns=["threshold", "fn", "fp", "_"]).drop(columns="_")
    if mode == "flat":
        counts["cost"] = [r[3] for r in core.cost_curve(y, p, c_fn, c_fp)]
    else:
        counts["cost"] = core.sweep_totals(p, *cm.contact_skip_costs(y, v))
    return counts


def _args(s, model=None, calibrated=None, mode=None):
    mode = mode or s.cost_mode
    return (model or s.model, s.calibrated if calibrated is None else calibrated, mode, float(s.c_fn),
            float(s.c_fp), float(s.c_offer), float(s.accept_rate))


def curve(s, split="val", model=None, calibrated=None, mode=None):
    """FN, FP and total cost at every grid threshold for the current settings."""
    m, cal, md, *rest = _args(s, model, calibrated, mode)
    return _curve(m, cal, split, md, *rest)


def swept_threshold(s, model=None, calibrated=None, mode=None):
    """Minimum-cost threshold on VALIDATION (core grid and tie rule): (threshold, validation cost)."""
    m, cal, md, *rest = _args(s, model, calibrated, mode)
    if md == "flat":
        y, p = arrays(m, "val", cal)
        t, cost, _ = core.pick_threshold(y, p, rest[0], rest[1])
        return t, float(cost)
    return core.pick_from_totals(_curve(m, cal, "val", md, *rest)["cost"].to_numpy())


def textbook_threshold(s, mode=None):
    """C_FP / (C_FP + C_FN) in flat mode; None in CLTV mode (the Bayes threshold is per customer)."""
    cm = s.cost_model(mode)
    return cm.bayes_threshold() if cm.mode == "flat" else None


def outcome(s, contact, split="test", mode=None):
    """core.summarise for a contact vector, plus the reference policies."""
    cm = s.cost_model(mode)
    y, _ = arrays(s.model, split, False)
    v, _ = cltv(split)
    out = core.summarise(y, contact, cm.costs(y, contact, v), v, cm.retained_share())
    out["nobody_cost"] = float(cm.costs(y, np.zeros(len(y), bool), v).sum())
    out["everyone_cost"] = float(cm.costs(y, np.ones(len(y), bool), v).sum())
    out["saving_vs_nobody"] = out["nobody_cost"] - out["total_cost"]
    out["saving_vs_everyone"] = out["everyone_cost"] - out["total_cost"]
    return out


def at_threshold(s, t, split="test", model=None, calibrated=None, mode=None):
    """Outcome of contacting every customer with p >= t (core grid convention)."""
    m = model or s.model
    cal = s.calibrated if calibrated is None else calibrated
    _, p = arrays(m, split, cal)
    from dataclasses import replace
    return outcome(replace(s, model=m), p >= t, split, mode)


def selected(s, model=None):
    """The decision the sidebar implies: threshold swept on validation, scored once on test."""
    t, val_cost = swept_threshold(s, model)
    out = at_threshold(s, t, model=model)
    out.update(threshold=t, val_cost=val_cost)
    return out


@st.cache_data(show_spinner=False)
def ratio_thresholds(model, calibrated, c_fp, ratios):
    """Validation-swept threshold (core.pick_threshold) at each C_FN/C_FP ratio, C_FP fixed."""
    y, p = arrays(model, "val", calibrated)
    return [core.pick_threshold(y, p, r * c_fp, c_fp)[0] for r in ratios]
