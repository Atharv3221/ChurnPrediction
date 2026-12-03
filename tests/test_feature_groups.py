"""Feature groups for grouped SHAP."""
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from churn.explain.common import SHAP_MODELS, values_path
from churn.explain.feature_groups import FEATURE_GROUPS, group_shap
from churn.paths import PROCESSED_DIR


def test_every_feature_in_exactly_one_group():
    features = list(pd.read_csv(PROCESSED_DIR / "X_test_raw.csv", nrows=1).columns)
    counts = Counter(f for feats in FEATURE_GROUPS.values() for f in feats)
    assert set(counts) == set(features)                      # every feature is grouped, nothing extra
    assert all(n == 1 for n in counts.values())               # and only once
    assert all(FEATURE_GROUPS.values())                       # no empty group


def test_grouped_values_sum_to_total_by_hand():
    vals = pd.DataFrame({"tenure": [0.5, -0.2], "LogTotalCharges": [0.1, 0.3],
                         "Contract_Month_to_month": [0.4, -0.6], "Contract_Two_year": [-0.1, 0.2]})
    g = group_shap(vals)
    assert g.loc[0, "tenure/history"] == pytest.approx(0.6)
    assert g.loc[1, "contract"] == pytest.approx(-0.4)
    assert np.allclose(g.sum(axis=1), vals.sum(axis=1))
    with pytest.raises(KeyError):
        group_shap(vals.assign(unknown_feature=0.0))


@pytest.mark.parametrize("model", list(SHAP_MODELS))
def test_grouped_values_sum_to_total_on_saved_shap(model):
    path = values_path(model)
    if not path.exists():
        pytest.skip("SHAP artifacts missing; run the pipeline first")
    vals = pd.read_csv(path, index_col="row")
    assert np.allclose(group_shap(vals).sum(axis=1), vals.sum(axis=1), atol=1e-9)
