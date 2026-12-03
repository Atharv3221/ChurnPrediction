"""Cost-sensitive threshold analysis for the MLP churn model.

Uses artifacts/mlp_probs.csv; the shared logic is in core.py.
Usage: venv/bin/python src/churn/cost/cost_mlp.py [--c-fn 500] [--c-fp 100]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # put src/ on the path when run as a script
from churn.cost.core import f2_from_joblib, run_cli  # noqa: E402
from churn.paths import ARTIFACTS_DIR  # noqa: E402

MODEL = "mlp"
TITLE = "MLP"
NOTE = "MLP (32-16, relu, adam) trained with balanced sample weights, 34 features."

if __name__ == "__main__":
    run_cli(MODEL, TITLE, NOTE, lambda: f2_from_joblib(ARTIFACTS_DIR / f"{MODEL}.joblib"), __doc__)
