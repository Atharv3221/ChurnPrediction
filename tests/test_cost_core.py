"""Unit tests for the shared cost logic in churn.cost.core."""
import numpy as np
import pytest

from churn.cost.core import GRID, confusion, cost_curve, evaluate, pick_threshold


def test_pick_threshold_ties_go_to_lower_threshold():
    # Every threshold in (0.2, 0.8] separates the classes perfectly, so cost is 0 on 0.21 ... 0.80.
    y = np.array([0, 1])
    p = np.array([0.2, 0.8])
    t, cost, curve = pick_threshold(y, p, c_fn=500, c_fp=100)
    tied = [r[0] for r in curve if r[3] == 0]
    assert len(tied) > 1
    assert cost == 0
    assert t == min(tied) == 0.21


def test_pick_threshold_ties_between_separate_regions():
    # Churner at 0.3, non-churner at 0.7, C_FN == C_FP == 100.
    #   t <= 0.30: target both     -> 1 FP  -> 100
    #   0.30 < t <= 0.70: only FP+FN -> 200
    #   t > 0.70: target nobody    -> 1 FN  -> 100
    # The minimum (100) is reached in two separate regions; the lowest threshold must win.
    y = np.array([1, 0])
    p = np.array([0.3, 0.7])
    t, cost, curve = pick_threshold(y, p, c_fn=100, c_fp=100)
    costs = {r[0]: r[3] for r in curve}
    assert costs[0.30] == 100 and costs[0.31] == 200 and costs[0.71] == 100 and costs[0.99] == 100
    assert t == GRID[0] == 0.01
    assert cost == 100


def test_confusion_and_cost_arithmetic():
    # Hand-checked example, threshold 0.5 (proba >= t is targeted, so 0.5 itself is targeted).
    y = np.array([1, 1, 0, 0, 1])
    p = np.array([0.9, 0.3, 0.6, 0.1, 0.5])
    #             TP   FN   FP   TN   TP
    assert confusion(y, p, 0.5) == (1, 1, 1, 2)  # (tn, fp, fn, tp)

    r = evaluate(y, p, 0.5, c_fn=500, c_fp=100)
    assert (r["tn"], r["fp"], r["fn"], r["tp"]) == (1, 1, 1, 2)
    assert r["total_cost"] == 1 * 500 + 1 * 100 == 600
    assert r["cost_per_customer"] == pytest.approx(120.0)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["accuracy"] == pytest.approx(3 / 5)
    # Target nobody = 3 churners x 500 = 1500.
    assert r["savings_vs_nobody"] == 1500 - 600
    assert r["savings_vs_nobody_pct"] == pytest.approx(0.6)


def test_cost_curve_matches_evaluate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = rng.random(200)
    for t, fn, fp, cost in cost_curve(y, p, 500, 100):
        r = evaluate(y, p, t, 500, 100)
        assert (fn, fp, cost) == (r["fn"], r["fp"], r["total_cost"])
