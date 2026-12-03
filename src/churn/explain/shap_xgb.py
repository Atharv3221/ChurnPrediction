"""SHAP values for the XGBoost model (TreeExplainer).

Explains the saved booster (artifacts/xgboost.json) on the RAW (unscaled) features it was trained on. The saved
booster holds every round trained before early stopping ended; predictions use only the first n_trees_used trees
(artifacts/xgboost_metrics.json), so the explainer is given exactly those trees. Values are computed on the TEST set
in log-odds (raw, uncalibrated output). Writes artifacts/shap_xgboost_values.csv, its meta JSON and global plots.

Usage: venv/bin/python src/churn/explain/shap_xgb.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import shap
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # put src/ on the path when run as a script
from churn.explain.common import global_plots, load_features, save_shap  # noqa: E402
from churn.paths import ARTIFACTS_DIR  # noqa: E402

MODEL = "xgboost"


def main():
    n_trees = json.loads((ARTIFACTS_DIR / "xgboost_metrics.json").read_text())["n_trees_used"]
    clf = xgb.XGBClassifier()
    clf.load_model(ARTIFACTS_DIR / "xgboost.json")
    booster = clf.get_booster()[:n_trees]
    X_test = load_features("test", "raw")
    feats = list(X_test.columns)
    explainer = shap.TreeExplainer(booster)
    values = explainer.shap_values(X_test)
    base = float(np.ravel(explainer.expected_value)[0])
    margin = booster.predict(xgb.DMatrix(X_test), output_margin=True)
    err = float(np.abs(base + values.sum(axis=1) - margin).max())
    # the sliced booster must reproduce the saved test probabilities
    saved = __import__("pandas").read_csv(ARTIFACTS_DIR / "xgboost_probs.csv").query("split == 'test'").proba.to_numpy()
    prob_err = float(np.abs(1 / (1 + np.exp(-margin)) - saved).max())
    if err > 1e-4 or prob_err > 1e-5:
        raise SystemExit(f"SHAP check failed: additivity {err:.2e}, probability {prob_err:.2e}")
    save_shap(MODEL, values, base, feats, {"explainer": "TreeExplainer (tree_path_dependent)",
                                           "features_used": "raw (unscaled)", "n_trees": n_trees,
                                           "background": "tree path statistics (no background set)",
                                           "additivity_max_error": err, "probability_check_max_error": prob_err})
    global_plots(MODEL, "XGBoost")
    print(f"{MODEL}: SHAP on {len(X_test)} test rows with {n_trees} trees, base {base:.4f}, additivity error {err:.1e}")


if __name__ == "__main__":
    main()
