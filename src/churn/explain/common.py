"""Shared helpers for the SHAP scripts: loading features, saving SHAP values and the global plots.

SHAP values explain the model's RAW output, i.e. the log-odds (margin) of the uncalibrated model. Calibration
(Platt or isotonic) is a monotone map applied afterwards, so it does not change which features drive a prediction
or their ranking.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # put src/ on the path when run as a script
from churn.paths import ARTIFACTS_DIR, PROCESSED_DIR, SHAP_PLOTS_DIR  # noqa: E402

SHAP_MODELS = {"logistic_regression": "Logistic Regression", "xgboost": "XGBoost"}
DEPENDENCE = ["tenure", "MonthlyCharges", "Contract_Month_to_month", "Contract_One_year", "Contract_Two_year"]
SEED = 42  # shap's beeswarm/scatter shuffle and jitter points with numpy's global RNG; seed it so plots reproduce


def load_features(split, kind):
    """X_<split>_<kind>.csv (kind = raw, std or norm)."""
    return pd.read_csv(PROCESSED_DIR / f"X_{split}_{kind}.csv")


def values_path(model):
    return ARTIFACTS_DIR / f"shap_{model}_values.csv"


def meta_path(model):
    return ARTIFACTS_DIR / f"shap_{model}_meta.json"


def save_shap(model, values, base_value, columns, meta):
    """artifacts/shap_<model>_values.csv (row = test row index, one column per feature) and a meta JSON."""
    df = pd.DataFrame(values, columns=columns)
    df.index.name = "row"
    df.to_csv(values_path(model))
    meta_path(model).write_text(json.dumps({"model": model, "base_value": float(base_value),
                                            "output": "log-odds (raw margin) of the uncalibrated model",
                                            "split": "test", "n_rows": int(len(df)), "features": list(columns),
                                            **meta}, indent=2))


def load_shap(model):
    """(values DataFrame indexed by test row, meta dict)."""
    return pd.read_csv(values_path(model), index_col="row"), json.loads(meta_path(model).read_text())


def explanation(model, rows=None):
    """shap.Explanation for test rows, displayed with the RAW (unscaled) feature values for readability."""
    vals, meta = load_shap(model)
    X = load_features("test", "raw")[meta["features"]]
    if rows is not None:
        vals, X = vals.iloc[rows], X.iloc[rows]
    return shap.Explanation(values=vals.to_numpy(), base_values=np.full(len(vals), meta["base_value"]),
                            data=X.to_numpy(), feature_names=meta["features"])


def _save(path):
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close("all")


def global_plots(model, title):
    """Beeswarm, mean |SHAP| bar and dependence plots for one model."""
    SHAP_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    ex = explanation(model)
    np.random.seed(SEED)
    shap.plots.beeswarm(ex, max_display=15, show=False)
    plt.title(f"{title}: SHAP values on test (log-odds)", loc="left", fontsize=11)
    _save(SHAP_PLOTS_DIR / f"beeswarm_{model}.png")
    shap.plots.bar(ex, max_display=15, show=False)
    plt.title(f"{title}: mean |SHAP| on test (log-odds)", loc="left", fontsize=11)
    _save(SHAP_PLOTS_DIR / f"bar_{model}.png")
    fig, axes = plt.subplots(1, len(DEPENDENCE), figsize=(4.2 * len(DEPENDENCE), 3.8))
    np.random.seed(SEED)
    for ax, feat in zip(axes, DEPENDENCE):
        shap.plots.scatter(ex[:, feat], ax=ax, show=False, color="#2a78d6")
        ax.set_title(feat, fontsize=10)
    fig.suptitle(f"{title}: SHAP dependence (x = raw feature value)", x=0.01, ha="left", fontsize=11)
    _save(SHAP_PLOTS_DIR / f"dependence_{model}.png")


def waterfall_figure(model, row, title):
    """Waterfall plot of one test row as a matplotlib figure (not saved; the app shows it in memory)."""
    shap.plots.waterfall(explanation(model, [row])[0], max_display=10, show=False)
    fig = plt.gcf()
    plt.title(title, loc="left", fontsize=10)
    plt.tight_layout()
    return fig


def waterfall(model, row, title, path):
    waterfall_figure(model, row, title)
    _save(path)
