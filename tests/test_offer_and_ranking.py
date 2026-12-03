"""offer_frac conversion and the expected-profit ranking (hand-made examples)."""
import numpy as np
import pandas as pd
import pytest

from churn.cost import core
from churn.cost.core import CostModel, budget_contact, cost_args, offer_from_frac, rank_order
from churn.paths import PROCESSED_DIR


def test_offer_from_frac():
    assert offer_from_frac(0.10, 4000) == pytest.approx(400)
    assert offer_from_frac(0.05, 2000) == pytest.approx(100)


def test_offer_frac_overrides_c_offer(monkeypatch):
    monkeypatch.setattr(core, "train_mean_cltv", lambda: 2000.0)
    a = cost_args("x", ["--c-offer", "999", "--offer-frac", "0.05"])
    assert a.c_offer == pytest.approx(100.0)            # 0.05 x 2000, --offer-frac wins
    assert "offer_frac 0.05" in a.c_offer_source
    b = cost_args("x", ["--c-offer", "250"])
    assert b.c_offer == 250 and b.offer_frac is None     # --c-offer still works on its own
    with pytest.raises(SystemExit):
        cost_args("x", ["--offer-frac", "0"])


def test_train_mean_cltv_uses_training_split_only():
    path = PROCESSED_DIR / "cltv_train.csv"
    if not path.exists():
        pytest.skip("cltv_train.csv missing; run cltv_data.py first")
    assert core.train_mean_cltv() == pytest.approx(pd.read_csv(path).CLTV.mean())


def test_rankings_by_risk_and_by_expected_profit():
    # a = 0.3, c_offer = 100. Expected profit p*a*v - c:
    #   customer 0: 0.9*0.3*1000 - 100 = 170
    #   customer 1: 0.5*0.3*4000 - 100 = 500
    #   customer 2: 0.2*0.3*6000 - 100 = 260
    p = np.array([0.9, 0.5, 0.2])
    v = np.array([1000.0, 4000.0, 6000.0])
    cm = CostModel("cltv", c_offer=100, accept_rate=0.3)
    assert cm.contact_value(p, v) == pytest.approx([170, 500, 260])
    assert rank_order(p, "risk").tolist() == [0, 1, 2]
    assert rank_order(p, "profit", v, cm).tolist() == [1, 2, 0]
    assert budget_contact(p, 1, "risk").tolist() == [True, False, False]
    assert budget_contact(p, 2, "profit", v, cm).tolist() == [False, True, True]
    # the order does not depend on c_offer (a constant shift of every expected profit)
    assert rank_order(p, "profit", v, CostModel("cltv", c_offer=900, accept_rate=0.3)).tolist() == [1, 2, 0]


def test_budget_profit_by_hand():
    # Same three customers, all churners, budget k = 1. Realised profit of contacting churner i = a*v_i - c.
    y = np.array([1, 1, 1])
    p = np.array([0.9, 0.5, 0.2])
    v = np.array([1000.0, 4000.0, 6000.0])
    cm = CostModel("cltv", c_offer=100, accept_rate=0.3)
    nobody = cm.costs(y, np.zeros(3, bool), v).sum()                        # 11,000
    for by, expected in (("risk", 0.3 * 1000 - 100), ("profit", 0.3 * 4000 - 100)):
        c = budget_contact(p, 1, by, v, cm)
        assert nobody - cm.costs(y, c, v).sum() == pytest.approx(expected)  # 200 and 1,100
