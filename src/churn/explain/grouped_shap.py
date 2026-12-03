"""Grouped SHAP: sum each customer's SHAP values within feature groups (src/churn/explain/feature_groups.py).

Reads only artifacts/shap_<model>_values.csv (test set, log-odds). Writes artifacts/shap_<model>_grouped.csv,
artifacts/shap_grouped.json (mean |grouped SHAP|, group ranks, Spearman correlation of the LR and XGBoost group
rankings next to the feature-level one) and results/plots/shap/grouped_bar_<model>.png.

Usage: venv/bin/python src/churn/explain/grouped_shap.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # put src/ on the path when run as a script
from churn.explain.common import SHAP_MODELS, load_shap  # noqa: E402
from churn.explain.feature_groups import FEATURE_GROUPS, group_shap  # noqa: E402
from churn.paths import ARTIFACTS_DIR, SHAP_PLOTS_DIR  # noqa: E402

OUT_JSON = ARTIFACTS_DIR / "shap_grouped.json"
BAR = "#2a78d6"  # dataviz reference palette, categorical slot 1 (single series)


def plot_bar(model, title, imp):
    s = imp.sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(s.index, s.to_numpy(), color=BAR, height=0.6)
    for y, v in enumerate(s.to_numpy()):
        ax.text(v, y, f"  {v:.3f}", va="center", fontsize=9, color="#0b0b0b")
    ax.set_xlabel("Mean |grouped SHAP| on test (log-odds)")
    ax.set_title(f"{title}: feature groups by mean |summed SHAP|", loc="left", fontsize=11)
    ax.set_xlim(0, s.max() * 1.18)
    ax.grid(axis="x", color="#e5e4e0", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(SHAP_PLOTS_DIR / f"grouped_bar_{model}.png", dpi=120)
    plt.close(fig)


def main():
    SHAP_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    imp, feat_imp, out = {}, {}, {"groups": FEATURE_GROUPS, "models": {}}
    for model, title in SHAP_MODELS.items():
        vals, meta = load_shap(model)
        grouped = group_shap(vals)
        err = float(np.abs(grouped.sum(axis=1) - vals.sum(axis=1)).max())
        if err > 1e-9:
            raise SystemExit(f"{model}: grouped SHAP does not sum to the per-customer total (max error {err:.1e})")
        grouped.to_csv(ARTIFACTS_DIR / f"shap_{model}_grouped.csv")
        imp[model] = grouped.abs().mean()
        feat_imp[model] = vals.abs().mean()
        members = vals.abs().mean()
        out["models"][model] = {
            "mean_abs_grouped": {g: float(v) for g, v in imp[model].sort_values(ascending=False).items()},
            "rank": {g: int(r) for g, r in imp[model].rank(ascending=False, method="min").items()},
            # sum of the members' own mean |SHAP|: the gap to mean |grouped| shows how much members cancel out
            "sum_member_mean_abs": {g: float(members[f].sum()) for g, f in FEATURE_GROUPS.items()},
            "sum_check_max_error": err, "base_value": meta["base_value"],
        }
        plot_bar(model, title, imp[model])
    lr, xgb = "logistic_regression", "xgboost"
    g_rho, f_rho = spearmanr(imp[lr], imp[xgb]), spearmanr(feat_imp[lr], feat_imp[xgb])
    out["spearman"] = {
        "group_level": float(g_rho.statistic), "group_level_p": float(g_rho.pvalue),
        "feature_level": float(f_rho.statistic), "feature_level_p": float(f_rho.pvalue),
        "n_groups": len(FEATURE_GROUPS), "n_features": int(len(feat_imp[lr])),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    for m in SHAP_MODELS:
        print(m, [(g, round(v, 3)) for g, v in out["models"][m]["mean_abs_grouped"].items()])
    print(f"Spearman LR vs XGBoost: group level {out['spearman']['group_level']:.3f} "
          f"({len(FEATURE_GROUPS)} groups), feature level {out['spearman']['feature_level']:.3f}")
    print(f"wrote {OUT_JSON.name}, shap_<model>_grouped.csv, grouped_bar_<model>.png")


if __name__ == "__main__":
    main()
