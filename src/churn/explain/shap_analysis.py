"""SHAP analysis: rank comparison, example customers, agreement with stated churn reasons, link to budget targeting.

Reads only saved artifacts (SHAP values, probabilities, cost JSONs, churn reasons, CLTV) and feature files.
Writes artifacts/shap_analysis.json and waterfall plots in results/plots/shap/.

Usage: venv/bin/python src/churn/explain/shap_analysis.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # put src/ on the path when run as a script
from churn.cost.core import CostModel, budget_contact, load_cltv, load_probs, offer_from_frac, train_mean_cltv  # noqa: E402
from churn.explain.agreement import agreement, category_hits, permutation_test  # noqa: E402
from churn.explain.common import SHAP_MODELS, load_features, load_shap, waterfall  # noqa: E402
from churn.explain.reason_map import CATEGORIES, FEATURE_CATEGORY, REASON_CATEGORY  # noqa: E402
from churn.paths import ARTIFACTS_DIR, CHURN_REASONS, SHAP_ANALYSIS, SHAP_PLOTS_DIR  # noqa: E402

TOP_N = 15
TOP_K_REASON = 3
N_PERM = 1000
SEED = 42
BUDGET = {"accept_rate": 0.3, "offer_frac": 0.10, "K_pct": 10}
TOP_SHAP_FEATURES = 5
CONTRACTS = ["Contract_Month_to_month", "Contract_One_year", "Contract_Two_year"]


def mean_abs(model):
    vals, _ = load_shap(model)
    return vals.abs().mean()


def rank_table():
    lr = joblib.load(ARTIFACTS_DIR / "logistic_regression.joblib")
    coef = pd.Series(np.abs(lr["model"].coef_.ravel()), index=lr["feature_names"])
    imp = {"lr_shap": mean_abs("logistic_regression"), "xgb_shap": mean_abs("xgboost"), "lr_coef": coef}
    ranks = pd.DataFrame({k: v.rank(ascending=False, method="min").astype(int) for k, v in imp.items()})
    top = imp["lr_shap"].sort_values(ascending=False).index[:TOP_N]
    pairs = [("lr_shap", "xgb_shap"), ("lr_shap", "lr_coef"), ("xgb_shap", "lr_coef")]
    rho = {f"{a}_vs_{b}": {"all_features": float(spearmanr(ranks[a], ranks[b]).statistic),
                           "top15_by_lr_shap": float(spearmanr(ranks.loc[top, a], ranks.loc[top, b]).statistic)}
           for a, b in pairs}
    rows = [{"feature": f, "lr_shap_rank": int(ranks.loc[f, "lr_shap"]), "xgb_shap_rank": int(ranks.loc[f, "xgb_shap"]),
             "lr_coef_rank": int(ranks.loc[f, "lr_coef"]), "lr_mean_abs_shap": float(imp["lr_shap"][f]),
             "xgb_mean_abs_shap": float(imp["xgb_shap"][f]), "lr_coef": float(lr["model"].coef_.ravel()[lr["feature_names"].index(f)])}
            for f in top]
    top5 = {m: list(mean_abs(m).sort_values(ascending=False).index[:TOP_SHAP_FEATURES]) for m in SHAP_MODELS}
    return {"rows": rows, "spearman": rho, "top5": top5, "n_features": int(len(ranks))}


def examples(model, name, ids):
    """One TP, one FN and one FP at the model's flat validation-selected threshold (the one nearest the group median
    probability, i.e. a typical case), with a waterfall plot each."""
    t = json.loads((ARTIFACTS_DIR / f"cost_{model}.json").read_text())["val_optimal_threshold"]
    _, _, y, p = load_probs(ARTIFACTS_DIR / f"{model}_probs.csv")
    vals, _ = load_shap(model)
    X = load_features("test", "raw")
    groups = {"TP": (y == 1) & (p >= t), "FN": (y == 1) & (p < t), "FP": (y == 0) & (p >= t)}
    out = {"threshold": t}
    for g, mask in groups.items():
        rows = np.flatnonzero(mask)
        row = int(rows[np.argmin(np.abs(p[rows] - np.median(p[rows])))])
        s = vals.iloc[row]
        drivers = s.reindex(s.abs().sort_values(ascending=False).index)[:5]
        path = SHAP_PLOTS_DIR / f"waterfall_{model}_{g.lower()}.png"
        waterfall(model, row, f"{name}, {g}: test row {row} ({ids[row]}), p = {p[row]:.3f}, threshold {t:.2f}", path)
        out[g] = {"row": row, "customer_id": str(ids[row]), "proba": float(p[row]), "group_size": int(mask.sum()),
                  "drivers": [{"feature": f, "shap": float(v), "value": float(X.loc[row, f])} for f, v in drivers.items()],
                  "plot": f"plots/shap/{path.name}"}
    return out


def reasons_block(ids, y):
    reasons = pd.read_csv(CHURN_REASONS).set_index("customerID")
    test_reason = reasons.loc[ids, "churn_reason"].to_numpy()
    churn_rows = np.flatnonzero(y == 1)
    counts = pd.Series(test_reason[churn_rows]).value_counts()
    cat = pd.Series([REASON_CATEGORY[r] for r in test_reason[churn_rows]], index=churn_rows)
    out = {"n_test_churners": int(len(churn_rows)), "missing_reason": int(pd.isna(test_reason[churn_rows]).sum()),
           "reason_counts": {r: int(n) for r, n in counts.items()},
           "category_counts": {c: int(n) for c, n in cat.value_counts().items()}, "models": {}}
    no_feature = [c for c in CATEGORIES if c != "other" and c not in FEATURE_CATEGORY.values()]
    out["categories_without_features"] = no_feature
    for model in SHAP_MODELS:
        vals, _ = load_shap(model)
        hits = category_hits(vals.loc[churn_rows], [c for c in CATEGORIES if c != "other"], TOP_K_REASON)
        out["models"][model] = {
            "agreement": agreement(hits, cat),
            "permutation": permutation_test(hits, cat, N_PERM, SEED),
            "permutation_excluding_no_feature_categories": permutation_test(hits, cat, N_PERM, SEED, exclude=no_feature),
        }
    return out


def budget_link(ids):
    mean_v = train_mean_cltv()
    cm = CostModel("cltv", c_offer=offer_from_frac(BUDGET["offer_frac"], mean_v), accept_rate=BUDGET["accept_rate"])
    X = load_features("test", "raw")
    out = {**BUDGET, "c_offer": cm.c_offer, "models": {}}
    for model in SHAP_MODELS:
        _, _, y, _ = load_probs(ARTIFACTS_DIR / f"{model}_probs.csv")
        _, _, yc, pc = load_probs(ARTIFACTS_DIR / f"{model}_probs_calibrated.csv")
        v, _ = load_cltv("test", y)
        k = int(round(len(y) * BUDGET["K_pct"] / 100))
        risk = budget_contact(pc, k, "risk")
        prof = budget_contact(pc, k, "profit", v, cm)
        vals, _ = load_shap(model)
        top5 = list(vals.abs().mean().sort_values(ascending=False).index[:TOP_SHAP_FEATURES])
        groups = {"profit_only": prof & ~risk, "risk_only": risk & ~prof, "both": prof & risk}
        res = {}
        for g, m in groups.items():
            res[g] = {"n": int(m.sum()), "mean_cltv": float(v[m].mean()), "mean_proba_calibrated": float(pc[m].mean()),
                      "churned_share": float(y[m].mean()),
                      "contract_mix": {c.replace("Contract_", ""): float(X.loc[m, c].mean()) for c in CONTRACTS},
                      "mean_abs_shap_top5": {f: float(vals.loc[m, f].abs().mean()) for f in top5}}
        out["models"][model] = {"k": k, "top5": top5, "groups": res}
    return out


def main():
    _, _, y, _ = load_probs(ARTIFACTS_DIR / "logistic_regression_probs.csv")
    _, ids = load_cltv("test", y)
    SHAP_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {"ranks": rank_table(),
           "examples": {m: examples(m, n, ids) for m, n in SHAP_MODELS.items()},
           "reasons": reasons_block(ids, y),
           "budget_link": budget_link(ids),
           "mapping": {"reason_category": REASON_CATEGORY, "feature_category": FEATURE_CATEGORY},
           "settings": {"top_k_reason": TOP_K_REASON, "n_perm": N_PERM, "seed": SEED, "top_n": TOP_N}}
    SHAP_ANALYSIS.write_text(json.dumps(out, indent=2))

    print("Spearman:", {k: round(v["all_features"], 3) for k, v in out["ranks"]["spearman"].items()})
    for m in SHAP_MODELS:
        e = out["examples"][m]
        print(m, {g: (e[g]["row"], round(e[g]["proba"], 3)) for g in ("TP", "FN", "FP")})
        pr = out["reasons"]["models"][m]["permutation"]
        print(f"  agreement {pr['observed']:.3f} vs perm {pr['perm_mean']:.3f}, p = {pr['p_value']:.3f}")
    print(f"wrote {SHAP_ANALYSIS.name} and waterfall plots")


if __name__ == "__main__":
    main()
