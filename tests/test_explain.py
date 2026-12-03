"""Reason/feature category mapping and the SHAP-reason agreement metric."""
import numpy as np
import pandas as pd
import pytest

from churn.explain.agreement import agreement, category_hits, permutation_test, top_positive
from churn.explain.reason_map import CATEGORIES, FEATURE_CATEGORY, REASON_CATEGORY
from churn.paths import CHURN_REASONS, PROCESSED_DIR


def test_every_reason_is_mapped():
    if not CHURN_REASONS.exists():
        pytest.skip("artifacts/churn_reasons.csv missing; run cltv_data.py first")
    reasons = set(pd.read_csv(CHURN_REASONS).churn_reason.dropna())
    assert reasons == set(REASON_CATEGORY)                  # every stated reason, and nothing invented
    assert set(REASON_CATEGORY.values()) <= set(CATEGORIES)


def test_every_feature_is_mapped():
    features = set(pd.read_csv(PROCESSED_DIR / "X_test_raw.csv", nrows=1).columns)
    assert features == set(FEATURE_CATEGORY)
    assert set(FEATURE_CATEGORY.values()) <= set(CATEGORIES) | {"none"}
    assert "other" not in FEATURE_CATEGORY.values()          # "other" reasons are unexplainable by design


def test_top_positive_ignores_negative_contributions():
    row = pd.Series({"MonthlyCharges": 0.5, "TechSupport": -0.9, "tenure": 0.2, "NumServices": 0.1, "gender": 0.05})
    assert top_positive(row, 3) == ["MonthlyCharges", "tenure", "NumServices"]
    assert top_positive(pd.Series({"a": -1.0, "b": -0.1}), 3) == []


def test_agreement_by_hand():
    # Three churners. Top-3 positive features and categories:
    #   r0: MonthlyCharges (price), tenure (none), TechSupport (support)  -> stated price      -> agree
    #   r1: NumServices (product/service), gender (none)                  -> stated support    -> disagree
    #   r2: OnlineSecurity (support), tenure (none)                       -> stated support    -> agree
    #   r3: anything                                                      -> stated other      -> not evaluated
    shap = pd.DataFrame({
        "MonthlyCharges": [0.9, -0.1, -0.2, 0.3], "tenure": [0.5, -0.3, 0.4, 0.1], "TechSupport": [0.4, -0.2, -0.1, 0.2],
        "NumServices": [0.1, 0.8, -0.3, 0.0], "gender": [0.0, 0.2, -0.1, 0.0], "OnlineSecurity": [-0.5, -0.4, 0.6, 0.0],
    }, index=[10, 11, 12, 13])
    cats = ["price", "competitor", "product/service", "support"]
    hits = category_hits(shap, cats, k=3)
    assert hits.loc[10].to_dict() == {"price": True, "competitor": False, "product/service": False, "support": True}
    reason = pd.Series(["price", "support", "support", "other"], index=[10, 11, 12, 13])
    a = agreement(hits, reason)
    assert (a["n"], a["agree"]) == (3, 2) and a["rate"] == pytest.approx(2 / 3)
    assert a["per_category"]["price"]["rate"] == 1.0
    assert a["per_category"]["support"]["rate"] == pytest.approx(0.5)


def test_permutation_detects_real_agreement_and_not_chance():
    rng = np.random.default_rng(0)
    cats = ["price", "support"]
    n = 200
    stated = pd.Series(rng.choice(cats, n))
    # explanations that always point at the stated category -> agreement 1, far above chance
    hits = pd.DataFrame({c: (stated == c).to_numpy() for c in cats})
    res = permutation_test(hits, stated, n_perm=200, seed=1)
    assert res["observed"] == 1.0 and res["p_value"] < 0.01
    # explanations unrelated to the stated reason -> p-value not small
    noise = pd.DataFrame({c: rng.random(n) < 0.5 for c in cats})
    assert permutation_test(noise, stated, n_perm=200, seed=1)["p_value"] > 0.05
