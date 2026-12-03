"""Flat cost mode must reproduce the pre-CLTV results exactly (needs the pipeline's artifacts/)."""
import pytest

from churn.cost.core import CostModel, analyse, load_probs, pick_from_totals, sweep_totals
from churn.paths import ARTIFACTS_DIR

# Validation-selected threshold, validation cost and test cost at C_FN=500, C_FP=100 (results/cost_comparison.md).
EXPECTED = {"logistic_regression": (0.45, 46_600, 44_600), "mlp": (0.48, 46_800, 42_000),
            "xgboost": (0.44, 48_700, 45_000)}


@pytest.mark.parametrize("model", list(EXPECTED))
def test_flat_results_unchanged(model):
    probs = ARTIFACTS_DIR / f"{model}_probs.csv"
    if not probs.exists():
        pytest.skip("artifacts missing; run the pipeline first")
    o = analyse(model, probs, (0.5, "test"), 500.0, 100.0)
    t, vc, tc = EXPECTED[model]
    assert (o["val_optimal_threshold"], o["val_min_cost"], o["test"]["cost_optimal"]["total_cost"]) == (t, vc, tc)
    # the per-customer machinery in flat mode gives the same answer
    yv, pv, _, _ = load_probs(probs)
    assert pick_from_totals(sweep_totals(pv, *CostModel("flat", 500, 100).contact_skip_costs(yv))) == (t, vc)
