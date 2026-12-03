"""Per-customer (CLTV) cost model and the per-customer Bayes rule."""
import numpy as np
import pytest

from churn.cost.core import (GRID, CostModel, cost_args, cost_curve, customer_costs, flat_counts_weighted,
                             flat_customer_costs, pick_from_totals, pick_threshold, summarise, sweep_totals)


def test_customer_costs_each_outcome():
    # churner missed, churner contacted, non-churner contacted, non-churner left alone
    y = np.array([1, 1, 0, 0])
    contact = np.array([False, True, True, False])
    v = np.array([4000.0, 5000.0, 3000.0, 6000.0])
    c = customer_costs(y, contact, v, c_offer=100, accept_rate=0.3)
    assert c.tolist() == [4000.0, 100 + 0.7 * 5000.0, 100.0, 0.0]  # FN = v, TP = c + (1-a)v, FP = c, TN = 0


def test_summarise_cltv_saved_and_counts():
    y = np.array([1, 1, 0, 0])
    contact = np.array([False, True, True, False])
    v = np.array([4000.0, 5000.0, 3000.0, 6000.0])
    m = CostModel("cltv", c_offer=100, accept_rate=0.3)
    s = summarise(y, contact, m.costs(y, contact, v), v, m.retained_share())
    assert (s["tp"], s["fp"], s["fn"], s["tn"], s["n_contacted"]) == (1, 1, 1, 1, 2)
    assert s["total_cost"] == pytest.approx(4000 + 3600 + 100)
    assert s["cltv_saved"] == pytest.approx(0.3 * 5000)
    # net saving vs nobody (cost 9000) = expected CLTV saved - offers sent
    assert 9000 - s["total_cost"] == pytest.approx(s["cltv_saved"] - 100 * s["n_contacted"])


def test_bayes_threshold_and_rule():
    m = CostModel("cltv", c_offer=100, accept_rate=0.3)
    v = np.array([2000.0, 5000.0])
    assert m.bayes_threshold(v) == pytest.approx([100 / 600, 100 / 1500])
    # strictly greater: exactly at the threshold the two actions cost the same -> do not contact
    p = np.array([100 / 600, 0.07])
    assert m.bayes_contact(p, v).tolist() == [False, True]


def test_bayes_rule_minimises_expected_cost():
    m = CostModel("cltv", c_offer=150, accept_rate=0.25)
    rng = np.random.default_rng(1)
    p, v = rng.random(500), rng.uniform(2000, 6500, 500)
    exp_contact = 150 + p * 0.75 * v          # E[cost | contact]
    exp_skip = p * v                          # E[cost | skip]
    assert np.array_equal(m.bayes_contact(p, v), exp_contact < exp_skip)
    assert np.allclose(m.contact_value(p, v), exp_skip - exp_contact)


def test_flat_cost_model_matches_flat_formulas():
    m = CostModel("flat", c_fn=500, c_fp=100)
    assert m.bayes_threshold() == pytest.approx(1 / 6)
    y = np.array([1, 1, 0, 0, 1])
    contact = np.array([True, False, True, False, True])
    assert m.costs(y, contact).sum() == 1 * 500 + 1 * 100
    assert np.array_equal(flat_customer_costs(y, contact, 500, 100), m.costs(y, contact))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_vectorised_sweep_matches_pick_threshold_including_ties(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 300)
    p = np.round(rng.random(300), 2)  # coarse values -> many exact ties on the grid
    t_ref, c_ref, _ = pick_threshold(y, p, 500, 100)
    cc, cs = CostModel("flat", 500, 100).contact_skip_costs(y)
    t, c = pick_from_totals(sweep_totals(p, cc, cs))
    assert (t, c) == (t_ref, c_ref)
    assert np.array_equal(sweep_totals(p, cc, cs), [r[3] for r in cost_curve(y, p, 500, 100)])


def test_weighted_counts_match_resampled_data():
    rng = np.random.default_rng(3)
    y, p = rng.integers(0, 2, 200), rng.random(200)
    idx = rng.integers(0, 200, size=(5, 200))
    W = np.stack([np.bincount(i, minlength=200) for i in idx])
    fn, fp = flat_counts_weighted(y, p, W)
    for b in range(5):
        curve = cost_curve(y[idx[b]], p[idx[b]], 1, 0)
        assert fn[b].tolist() == [r[1] for r in curve]
        assert fp[b].tolist() == [r[2] for r in cost_curve(y[idx[b]], p[idx[b]], 0, 1)]
        totals = sweep_totals(p, *CostModel("flat", 500, 100).contact_skip_costs(y), weights=W[b])
        assert pick_from_totals(totals)[0] == pick_threshold(y[idx[b]], p[idx[b]], 500, 100)[0]


def test_cost_args_defaults_are_flat_and_labelled_assumptions():
    a = cost_args("x", [])
    assert (a.cost_mode, a.c_fn, a.c_fp, a.c_offer, a.accept_rate) == ("flat", 500.0, 100.0, 100.0, 0.3)
    with pytest.raises(SystemExit):
        cost_args("x", ["--accept-rate", "0"])
