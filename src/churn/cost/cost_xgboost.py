"""Cost-sensitive threshold analysis for the XGBoost churn model.

Uses artifacts/xgboost_probs.csv; the shared logic is in core.py.
Usage: venv/bin/python src/churn/cost/cost_xgboost.py [--c-fn 500] [--c-fp 100]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # put src/ on the path when run as a script
from churn.cost.core import f2_from_json, run_cli  # noqa: E402
from churn.paths import ARTIFACTS_DIR  # noqa: E402

MODEL = "xgboost"
TITLE = "XGBoost"
NOTE = "XGBoost (depth 3, 113 trees, `scale_pos_weight` ≈ 2.77), 34 features."

if __name__ == "__main__":
    run_cli(MODEL, TITLE, NOTE, lambda: f2_from_json(ARTIFACTS_DIR / f"{MODEL}_metrics.json"), __doc__)
