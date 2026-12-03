"""The fixed-budget paired bootstrap used by budget_targeting.py."""
import numpy as np
import pytest

from churn.cost.budget_targeting import budget_bootstrap
from churn.cost.core import CostModel, rank_order


def test_fixed_budget_bootstrap_offer_cost_cancels():
    rng = np.random.default_rng(0)
    n = 300
    y, p, v = rng.integers(0, 2, n), rng.random(n), rng.uniform(2000, 6500, n)
    W = np.stack([np.bincount(i, minlength=n) for i in rng.integers(0, n, size=(200, n))])
    res = []
    for c in (100.0, 900.0):
        cm = CostModel("cltv", c_offer=c, accept_rate=0.3)
        gain = cm.costs(y, np.zeros(n, bool), v) - cm.costs(y, np.ones(n, bool), v)
        res.append(budget_bootstrap(gain, rank_order(p, "profit", v, cm), rank_order(p, "risk"), 30, W))
    assert res[0]["ci_low"] == pytest.approx(res[1]["ci_low"])
    assert res[0]["ci_high"] == pytest.approx(res[1]["ci_high"])
    # with every customer drawn exactly once the "resample" is the original sample
    cm = CostModel("cltv", c_offer=100, accept_rate=0.3)
    gain = cm.costs(y, np.zeros(n, bool), v) - cm.costs(y, np.ones(n, bool), v)
    o_p, o_r = rank_order(p, "profit", v, cm), rank_order(p, "risk")
    one = budget_bootstrap(gain, o_p, o_r, 30, np.ones((1, n), int))
    assert one["ci_low"] == pytest.approx(gain[o_p[:30]].sum() - gain[o_r[:30]].sum())
