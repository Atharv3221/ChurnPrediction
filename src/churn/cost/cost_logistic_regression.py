"""Cost-sensitive threshold analysis for the Logistic Regression churn model.

Uses artifacts/logistic_regression_probs.csv; the shared logic is in core.py.
Usage: venv/bin/python src/churn/cost/cost_logistic_regression.py [--c-fn 500] [--c-fp 100]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # put src/ on the path when run as a script
from churn.cost.core import f2_from_joblib, run_cli  # noqa: E402
from churn.paths import ARTIFACTS_DIR  # noqa: E402

MODEL = "logistic_regression"
TITLE = "Logistic Regression"
NOTE = 'Logistic Regression with `class_weight="balanced"`, C=1, 34 features.'

if __name__ == "__main__":
    run_cli(MODEL, TITLE, NOTE, lambda: f2_from_joblib(ARTIFACTS_DIR / f"{MODEL}.joblib"), __doc__)
