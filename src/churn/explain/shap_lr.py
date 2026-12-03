"""SHAP values for the Logistic Regression model (LinearExplainer).

Explains the saved model (artifacts/logistic_regression.joblib) on the StandardScaler features it was trained on
(X_<split>_std.csv), with the TRAINING set as background. Values are computed on the TEST set and are in log-odds
(the raw, uncalibrated model output). Writes artifacts/shap_logistic_regression_values.csv, its meta JSON and the
global plots in results/plots/shap/.

Usage: venv/bin/python src/churn/explain/shap_lr.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import shap

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # put src/ on the path when run as a script
from churn.explain.common import global_plots, load_features, save_shap  # noqa: E402
from churn.paths import ARTIFACTS_DIR  # noqa: E402

MODEL = "logistic_regression"


def main():
    obj = joblib.load(ARTIFACTS_DIR / f"{MODEL}.joblib")
    model, feats = obj["model"], obj["feature_names"]
    X_bg, X_test = load_features("train", "std")[feats], load_features("test", "std")[feats]
    # all training rows as background (shap would otherwise subsample 100 of them)
    explainer = shap.LinearExplainer(model, shap.maskers.Independent(X_bg, max_samples=len(X_bg)))
    values = explainer.shap_values(X_test)
    base = float(np.ravel(explainer.expected_value)[0])
    margin = model.decision_function(X_test)
    err = float(np.abs(base + values.sum(axis=1) - margin).max())
    if err > 1e-6:
        raise SystemExit(f"SHAP values do not add up to the model output (max error {err:.2e})")
    save_shap(MODEL, values, base, feats, {"explainer": "LinearExplainer", "features_used": "std (StandardScaler)",
                                           "background": f"training set (n={len(X_bg)})", "additivity_max_error": err})
    global_plots(MODEL, "Logistic Regression")
    print(f"{MODEL}: SHAP on {len(X_test)} test rows, base {base:.4f}, additivity error {err:.1e}")


if __name__ == "__main__":
    main()
