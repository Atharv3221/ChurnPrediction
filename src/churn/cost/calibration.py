"""Probability calibration experiment: does the textbook threshold work once probabilities are calibrated?

For each model the calibrators are fitted WITHOUT the validation set:
  1. 5-fold stratified cross-validation on the TRAINING set with the model's final hyperparameters
     gives out-of-fold (OOF) churn probabilities for every training customer.
  2. Platt scaling (logistic regression on the log-odds) and isotonic regression are fitted on those
     OOF probabilities.
  3. Both calibrators are applied to the saved validation/test probabilities of the final model
     (artifacts/<model>_probs.csv). The final models are not retrained.

Validation is then used, as everywhere else, to sweep the cost-optimal threshold. The question is whether
the textbook Bayes threshold C_FP / (C_FP + C_FN) gives about the same test cost as the swept one after
calibration, at the configured costs and at every ratio of the sensitivity analysis.

Writes results/calibration_report.md, results/plots/calibration_<model>.png,
artifacts/calibration.json and artifacts/<model>_probs_calibrated.csv.

Usage: venv/bin/python src/churn/cost/calibration.py [--c-fn 500] [--c-fp 100]
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.utils.class_weight import compute_sample_weight  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # put src/ on the path when run as a script
from churn.cost.core import MODELS, SENS_RATIOS, cost_args, load_probs, money, pick_threshold  # noqa: E402
from churn.features import CONTINUOUS  # noqa: E402
from churn.models.train_logistic_regression import make_model as make_lr  # noqa: E402
from churn.models.train_mlp import PARAMS as MLP_PARAMS  # noqa: E402
from churn.paths import ARTIFACTS_DIR, PLOTS_DIR, PROCESSED_DIR, RESULTS_DIR  # noqa: E402

N_FOLDS = 5
SEED = 42
N_BINS = 10
N_BOOT = 5000
EPS = 1e-6
METHODS = {"uncalibrated": "Uncalibrated", "platt": "Platt (sigmoid)", "isotonic": "Isotonic"}
# Categorical slots 1-3 of the dataviz reference palette (validated light mode); markers give secondary encoding.
STYLE = {"uncalibrated": ("#2a78d6", "o"), "platt": ("#eb6834", "s"), "isotonic": ("#1baf7a", "^")}
OUT_JSON = ARTIFACTS_DIR / "calibration.json"
OUT_MD = RESULTS_DIR / "calibration_report.md"


# ---------------------------------------------------------------- out-of-fold predictions on train

def fit_predict(model, X_fit, y_fit, X_pred):
    """Fit `model` with its final hyperparameters on one fold and return churn probabilities."""
    if model == "logistic_regression":
        C = joblib.load(ARTIFACTS_DIR / "logistic_regression.joblib")["C"]
        return make_lr(C).fit(X_fit, y_fit).predict_proba(X_pred)[:, 1]
    if model == "mlp":
        sw = compute_sample_weight("balanced", y_fit)
        return MLPClassifier(**MLP_PARAMS).fit(X_fit, y_fit, sample_weight=sw).predict_proba(X_pred)[:, 1]
    if model == "xgboost":
        meta = json.loads((ARTIFACTS_DIR / "xgboost_metrics.json").read_text())
        params = dict(meta["params"])
        # The final model was early-stopped on validation; reuse its tree count so validation is never touched.
        params.pop("early_stopping_rounds", None)
        params["n_estimators"] = meta["n_trees_used"]
        return xgb.XGBClassifier(**params).fit(X_fit, y_fit, verbose=False).predict_proba(X_pred)[:, 1]
    raise ValueError(model)


def oof_probabilities(model, X_raw, y):
    """5-fold OOF probabilities. LR and MLP get StandardScaler on the continuous columns, refit per fold."""
    oof = np.zeros(len(y))
    for fit_idx, pred_idx in StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(X_raw, y):
        X_fit, X_pred = X_raw.iloc[fit_idx].copy(), X_raw.iloc[pred_idx].copy()
        if model in ("logistic_regression", "mlp"):
            scaler = StandardScaler().fit(X_fit[CONTINUOUS])
            X_fit[CONTINUOUS] = scaler.transform(X_fit[CONTINUOUS])
            X_pred[CONTINUOUS] = scaler.transform(X_pred[CONTINUOUS])
        oof[pred_idx] = fit_predict(model, X_fit, y[fit_idx], X_pred)
    return oof


# ---------------------------------------------------------------- calibrators and metrics

def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrators(p_oof, y):
    platt = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=1000).fit(logit(p_oof), y)  # unregularised Platt
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p_oof, y)
    return {
        "uncalibrated": lambda p: np.asarray(p, dtype=float),
        "platt": lambda p: platt.predict_proba(logit(p))[:, 1],
        "isotonic": lambda p: iso.predict(p),
    }, {"platt_slope": float(platt.coef_[0, 0]), "platt_intercept": float(platt.intercept_[0]),
        "isotonic_n_steps": int(len(iso.X_thresholds_))}


def reliability_bins(y, p, n_bins=N_BINS):
    """Equal-width bins on [0, 1]: (mean predicted, observed churn rate, count) for non-empty bins."""
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            rows.append((float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    return rows


def ece(y, p, n_bins=N_BINS):
    """Expected calibration error: count-weighted mean |observed rate - mean predicted| over 10 equal-width bins."""
    return sum(n * abs(obs - pred) for pred, obs, n in reliability_bins(y, p, n_bins)) / len(y)


def prob_metrics(y, p):
    return {"brier": float(brier_score_loss(y, p)), "ece": float(ece(y, p)),
            "log_loss": float(log_loss(y, np.clip(p, EPS, 1 - EPS))), "roc_auc": float(roc_auc_score(y, p)),
            "mean_proba": float(p.mean()), "churn_rate": float(y.mean())}


def row_costs(y, p, t, c_fn, c_fp):
    pred = p >= t
    return np.where((y == 1) & ~pred, c_fn, 0.0) + np.where((y == 0) & pred, c_fp, 0.0)


# ---------------------------------------------------------------- textbook vs swept threshold

def threshold_comparison(yv, pv, yt, pt, c_fn, c_fp, boot_idx):
    """Swept (validation) vs textbook threshold, both scored on test, with a paired bootstrap CI of the gap."""
    swept, val_cost, _ = pick_threshold(yv, pv, c_fn, c_fp)
    textbook = c_fp / (c_fp + c_fn)
    cs, ct = row_costs(yt, pt, swept, c_fn, c_fp), row_costs(yt, pt, textbook, c_fn, c_fp)
    diff = ct[boot_idx].sum(axis=1) - cs[boot_idx].sum(axis=1)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    gap = float(ct.sum() - cs.sum())
    return {
        "c_fn": c_fn, "c_fp": c_fp, "ratio": c_fn / c_fp,
        "swept_threshold": swept, "textbook_threshold": textbook,
        "val_cost_swept": float(val_cost), "val_cost_textbook": float(row_costs(yv, pv, textbook, c_fn, c_fp).sum()),
        "test_cost_swept": float(cs.sum()), "test_cost_textbook": float(ct.sum()),
        "gap": gap, "gap_pct": gap / cs.sum() if cs.sum() else 0.0,
        "gap_ci_low": float(lo), "gap_ci_high": float(hi),
        "within_noise": bool(lo <= 0 <= hi),
    }


# ---------------------------------------------------------------- outputs

def plot_reliability(model, title, yt, probs_test, metrics, out_png):
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(7, 7.6), gridspec_kw={"height_ratios": [3, 1.1]}, sharex=True)
    ax.plot([0, 1], [0, 1], color="#9a9994", lw=1, ls="--", label="Perfect calibration")
    edges = np.linspace(0, 1, 21)
    for m, label in METHODS.items():
        color, marker = STYLE[m]
        b = reliability_bins(yt, probs_test[m])
        ax.plot([r[0] for r in b], [r[1] for r in b], color=color, lw=2, marker=marker, ms=8,
                markeredgecolor="white", markeredgewidth=1.5,
                label=f"{label}: Brier {metrics[m]['brier']:.4f}, ECE {metrics[m]['ece']:.4f}")
        axh.hist(probs_test[m], bins=edges, histtype="step", lw=2, color=color)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Observed churn rate in bin")
    ax.set_title(f"{title}: reliability diagram on test (n={len(yt)}, 10 equal-width bins)", loc="left", fontsize=11)
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    axh.set_xlabel("Predicted churn probability")
    axh.set_ylabel("Customers")
    for a in (ax, axh):
        a.grid(color="#e5e4e0", lw=0.8)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def write_calibrated_probs(model, method, yv, pv_cal, yt, pt_cal):
    pd.concat([
        pd.DataFrame({"split": "val", "y_true": yv, "proba": pv_cal}),
        pd.DataFrame({"split": "test", "y_true": yt, "proba": pt_cal}),
    ]).to_csv(ARTIFACTS_DIR / f"{model}_probs_calibrated.csv", index=False)


def write_report(o):
    c_fn, c_fp = o["c_fn"], o["c_fp"]
    textbook = c_fp / (c_fp + c_fn)
    res = o["models"]
    L = ["# Probability Calibration and the Textbook Threshold\n",
         f"Generated by `venv/bin/python src/churn/cost/calibration.py --c-fn {c_fn:g} --c-fp {c_fp:g}`. "
         "Costs are the same placeholders as the rest of the pipeline.\n",
         "## Question\n",
         f"With calibrated probabilities, the Bayes-optimal rule is to target a customer when "
         f"P(churn) >= C_FP / (C_FP + C_FN) = {textbook:.4f}. All three models were trained with class weighting, "
         "which inflates their probabilities, so so far the threshold has been swept on validation instead. "
         "Does calibration make the textbook threshold as good as the swept one?\n",
         "## Method\n",
         f"- **Calibrators never see validation or test.** For each model, {N_FOLDS}-fold stratified CV on the "
         f"training set (n={o['n_train']}, same hyperparameters as the final model) produces out-of-fold "
         "probabilities. Platt scaling (logistic regression on the log-odds) and isotonic regression are fitted "
         "on those, then applied to the final model's saved validation and test probabilities.",
         "- Per-fold details: LR and MLP refit the StandardScaler on each fold's training part. XGBoost uses the "
         f"final model's tree count ({o['xgb_trees']}) instead of early stopping, because the final model was "
         "early-stopped on validation.",
         "- Validation is used only to sweep the threshold (grid 0.01-0.99, ties -> lower), exactly as in the "
         "cost analysis. Test is scored once per (model, calibration, cost ratio).",
         f"- Calibration metrics: Brier score and expected calibration error (ECE, {N_BINS} equal-width bins, "
         "count-weighted |observed - predicted|).",
         f"- 'Within noise' means the 95% paired-bootstrap CI ({N_BOOT} test resamples, seed {SEED}) of "
         "(textbook cost - swept cost) contains 0.\n",
         "## Calibration quality (test)\n",
         "| Model | Calibration | Brier | ECE | Log loss | ROC-AUC | Mean predicted | Actual churn rate |",
         "|---|---|---:|---:|---:|---:|---:|---:|"]
    for key, name in MODELS.items():
        for m, label in METHODS.items():
            t = res[key]["metrics"]["test"][m]
            L.append(f"| {name} | {label} | {t['brier']:.4f} | {t['ece']:.4f} | {t['log_loss']:.4f} | "
                     f"{t['roc_auc']:.4f} | {t['mean_proba']:.3f} | {t['churn_rate']:.3f} |")
    L.append("\nValidation shows the same pattern:\n")
    L.append("| Model | Calibration | Val Brier | Val ECE |\n|---|---|---:|---:|")
    for key, name in MODELS.items():
        for m, label in METHODS.items():
            v = res[key]["metrics"]["val"][m]
            L.append(f"| {name} | {label} | {v['brier']:.4f} | {v['ece']:.4f} |")
    L.append("")
    for key, name in MODELS.items():
        L.append(f"![{name} reliability diagram](plots/calibration_{key}.png)\n")

    L += [f"## Textbook vs swept threshold at C_FN = {money(c_fn)}, C_FP = {money(c_fp)}\n",
          "Gap = test cost at the textbook threshold - test cost at the validation-swept threshold "
          "(positive = textbook is worse).\n",
          "| Model | Calibration | Swept thr | Test cost (swept) | Textbook thr | Test cost (textbook) | Gap | Gap % | "
          "95% CI of gap | Within noise |",
          "|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for key, name in MODELS.items():
        for m, label in METHODS.items():
            r = res[key]["main"][m]
            L.append(f"| {name} | {label} | {r['swept_threshold']:.2f} | {money(r['test_cost_swept'])} | "
                     f"{r['textbook_threshold']:.4f} | {money(r['test_cost_textbook'])} | {r['gap']:+,.0f} | "
                     f"{r['gap_pct']:+.1%} | [{r['gap_ci_low']:+,.0f}, {r['gap_ci_high']:+,.0f}] | "
                     f"{'yes' if r['within_noise'] else '**no**'} |")
    L.append("")

    L += [f"## Across cost ratios (C_FP = {money(c_fp)}, C_FN = ratio x C_FP)\n",
          "Each cell: validation-swept threshold, then the test-cost gap of the textbook threshold (gap %); `*` = gap outside the bootstrap 95% CI "
          "(textbook significantly different).\n"]
    for key, name in MODELS.items():
        L.append(f"### {name}\n")
        L.append("| Ratio | Textbook thr | " + " | ".join(METHODS.values()) + " |")
        L.append("|---:|---:|" + "---|" * len(METHODS))
        for i, ratio in enumerate(o["ratios"]):
            cells = []
            for m in METHODS:
                r = res[key]["ratios"][m][i]
                cells.append(f"{r['swept_threshold']:.2f}, {r['gap']:+,.0f} ({r['gap_pct']:+.1%})"
                             + ("" if r["within_noise"] else " `*`"))
            L.append(f"| {ratio:g} | {res[key]['ratios']['uncalibrated'][i]['textbook_threshold']:.3f} | "
                     + " | ".join(cells) + " |")
        L.append("")

    L += ["## Summary across ratios\n",
          "| Model | Calibration | Ratios where textbook is within noise | Mean |gap| | Max |gap| | "
          "Mean |swept - textbook| thr |",
          "|---|---|---|---:|---:|---:|"]
    for key, name in MODELS.items():
        for m, label in METHODS.items():
            rs = res[key]["ratios"][m]
            ok = [f"{r['ratio']:g}" for r in rs if r["within_noise"]]
            L.append(f"| {name} | {label} | {', '.join(ok) or 'none'} ({len(ok)}/{len(rs)}) | "
                     f"{np.mean([abs(r['gap']) for r in rs]):,.0f} | {max(abs(r['gap']) for r in rs):,.0f} | "
                     f"{np.mean([abs(r['swept_threshold'] - r['textbook_threshold']) for r in rs]):.3f} |")
    L.append("")

    L += ["## Saved calibrated probabilities\n",
          "`artifacts/<model>_probs_calibrated.csv` has the same columns as `<model>_probs.csv` "
          "(split, y_true, proba). Because the file holds one probability per customer, it stores the calibrator "
          "with the lower **validation** Brier score; every method's numbers are in `artifacts/calibration.json`.\n",
          "| Model | Saved method | Val Brier |\n|---|---|---:|"]
    for key, name in MODELS.items():
        s = res[key]["saved_method"]
        L.append(f"| {name} | {METHODS[s]} | {res[key]['metrics']['val'][s]['brier']:.4f} |")
    L.append("")

    L += ["## Conclusion\n"] + [f"- {x}" for x in o["conclusion"]]
    OUT_MD.write_text("\n".join(L) + "\n")


def conclusion(o):
    res, c_fn, c_fp = o["models"], o["c_fn"], o["c_fp"]
    out = []
    un = {k: res[k]["metrics"]["test"]["uncalibrated"] for k in MODELS}
    out.append("Class weighting makes the raw probabilities badly miscalibrated: test ECE is "
               + ", ".join(f"{MODELS[k]} {un[k]['ece']:.3f}" for k in MODELS)
               + ", and the mean predicted probability ("
               + ", ".join(f"{un[k]['mean_proba']:.2f}" for k in MODELS)
               + f") is far above the {un['mlp']['churn_rate']:.3f} churn rate.")
    best = {k: min(("platt", "isotonic"), key=lambda m: res[k]["metrics"]["test"][m]["ece"]) for k in MODELS}
    out.append("Both calibrators fitted on out-of-fold training predictions fix most of this: best test ECE "
               + ", ".join(f"{MODELS[k]} {res[k]['metrics']['test'][best[k]]['ece']:.3f} ({METHODS[best[k]]})"
                           for k in MODELS)
               + ". Brier scores fall accordingly. Ranking (ROC-AUC) is essentially unchanged: Platt is monotone, "
               "isotonic only adds ties.")
    main_ok = {(k, m): res[k]["main"][m]["within_noise"] for k in MODELS for m in ("platt", "isotonic")}
    unc_main = {k: res[k]["main"]["uncalibrated"] for k in MODELS}
    out.append(f"At the configured costs (C_FN={c_fn:g}, C_FP={c_fp:g}) the textbook threshold applied to "
               "*uncalibrated* probabilities changes test cost vs the swept threshold by "
               + ", ".join(f"{MODELS[k]} {unc_main[k]['gap']:+,.0f} ({unc_main[k]['gap_pct']:+.1%}"
                           + ("" if unc_main[k]["within_noise"] else ", significant") + ")" for k in MODELS)
               + ". After calibration the swept thresholds move down to "
               + ", ".join(f"{res[k]['main'][m]['swept_threshold']:.2f}" for k in MODELS for m in ("platt", "isotonic"))
               + f" (textbook {c_fp / (c_fp + c_fn):.3f}) and the gaps are "
               + ", ".join(f"{MODELS[k]} {METHODS[m].split(' ')[0]} {res[k]['main'][m]['gap']:+,.0f}"
                           for k in MODELS for m in ("platt", "isotonic"))
               + (". All calibrated gaps are within bootstrap noise." if all(main_ok.values()) else
                  ". Calibrated gaps outside bootstrap noise: "
                  + ", ".join(f"{MODELS[k]} {METHODS[m]}" for (k, m), ok in main_ok.items() if not ok) + "."))
    for m in ("platt", "isotonic"):
        rows = [(k, r) for k in MODELS for r in res[k]["ratios"][m]]
        cnt = sum(r["within_noise"] for _, r in rows)
        sig = [f"{MODELS[k]} at ratio {r['ratio']:g} ({r['gap']:+,.0f}, textbook "
               f"{'worse' if r['gap'] > 0 else 'better'})" for k, r in rows if not r["within_noise"]]
        neg = sum(r["gap"] <= 0 for _, r in rows)
        out.append(f"Across all ratios with {METHODS[m]} calibration, the textbook threshold is within noise of the "
                   f"swept one in {cnt}/{len(rows)} (model, ratio) cases and costs the same or less in {neg}/{len(rows)}"
                   + (f". Outside noise: {'; '.join(sig)}." if sig else "."))
    rows_u = [r for k in MODELS for r in res[k]["ratios"]["uncalibrated"]]
    worse_u = sum((not r["within_noise"]) and r["gap"] > 0 for r in rows_u)
    better_u = sum((not r["within_noise"]) and r["gap"] < 0 for r in rows_u)
    out.append(f"For comparison, on uncalibrated probabilities the textbook threshold is within noise in "
               f"{sum(r['within_noise'] for r in rows_u)}/{len(rows_u)} cases, significantly worse in {worse_u} and "
               f"significantly better in {better_u}. It is worse because it sits too low on inflated probabilities "
               "(too many offers).")
    sw = [res[k]["main"][m]["swept_threshold"] for k in MODELS for m in ("platt", "isotonic")]
    out.append("Practical reading: after calibration the threshold can be set directly from the cost ratio. When "
               "real costs arrive (stage 5) no re-sweep on validation is needed, and the threshold is no longer "
               "chasing noise in a validation set of about 280 churners: at the configured costs the swept "
               f"calibrated thresholds range from {min(sw):.2f} to {max(sw):.2f} around the textbook "
               f"{c_fp / (c_fp + c_fn):.3f}. A non-significant gap "
               "is not proof of equality, because with about 280 test churners the confidence intervals are a few "
               "thousand wide.")
    return out


def main():
    args = cost_args(__doc__)
    c_fn, c_fp = args.c_fn, args.c_fp
    X_raw = pd.read_csv(PROCESSED_DIR / "X_train_raw.csv")
    y_tr = pd.read_csv(PROCESSED_DIR / "y_train.csv")["Churn"].to_numpy().astype(int)
    ratios = list(SENS_RATIOS)

    rng = np.random.default_rng(SEED)
    results, boot_idx = {}, None
    for key, name in MODELS.items():
        yv, pv, yt, pt = load_probs(ARTIFACTS_DIR / f"{key}_probs.csv")
        if boot_idx is None:
            boot_idx = rng.integers(0, len(yt), size=(N_BOOT, len(yt)))
        oof = oof_probabilities(key, X_raw, y_tr)
        cal, cal_params = fit_calibrators(oof, y_tr)
        pv_c = {m: f(pv) for m, f in cal.items()}
        pt_c = {m: f(pt) for m, f in cal.items()}

        metrics = {"oof_train": prob_metrics(y_tr, oof),
                   "val": {m: prob_metrics(yv, pv_c[m]) for m in METHODS},
                   "test": {m: prob_metrics(yt, pt_c[m]) for m in METHODS}}
        main_cmp = {m: threshold_comparison(yv, pv_c[m], yt, pt_c[m], c_fn, c_fp, boot_idx) for m in METHODS}
        ratio_cmp = {m: [threshold_comparison(yv, pv_c[m], yt, pt_c[m], r * c_fp, c_fp, boot_idx) for r in ratios]
                     for m in METHODS}
        saved = min(("platt", "isotonic"), key=lambda m: metrics["val"][m]["brier"])
        write_calibrated_probs(key, saved, yv, pv_c[saved], yt, pt_c[saved])
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        plot_reliability(key, name, yt, pt_c, metrics["test"], PLOTS_DIR / f"calibration_{key}.png")
        results[key] = {"calibrators": cal_params, "metrics": metrics, "main": main_cmp, "ratios": ratio_cmp,
                        "saved_method": saved}

        print(f"{name}: OOF train AUC {metrics['oof_train']['roc_auc']:.4f}, saved method {saved}")
        for m in METHODS:
            t, r = metrics["test"][m], main_cmp[m]
            print(f"  {m:>12} test Brier {t['brier']:.4f} ECE {t['ece']:.4f} | swept {r['swept_threshold']:.2f} "
                  f"cost {money(r['test_cost_swept'])} | textbook cost {money(r['test_cost_textbook'])} "
                  f"gap {r['gap']:+,.0f} CI [{r['gap_ci_low']:+,.0f}, {r['gap_ci_high']:+,.0f}]")

    meta = json.loads((ARTIFACTS_DIR / "xgboost_metrics.json").read_text())
    out = {"c_fn": c_fn, "c_fp": c_fp, "ratios": ratios, "n_folds": N_FOLDS, "n_bins": N_BINS, "n_boot": N_BOOT,
           "seed": SEED, "n_train": int(len(y_tr)), "xgb_trees": meta["n_trees_used"], "models": results}
    out["conclusion"] = conclusion(out)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    write_report(out)
    print(f"wrote {OUT_JSON.name}, {OUT_MD.name}, plots/calibration_<model>.png, <model>_probs_calibrated.csv")


if __name__ == "__main__":
    main()
