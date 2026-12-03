"""Shared cost-sensitive threshold analysis used by every cost_<model>.py script.

Cost = FN x C_FN + FP x C_FP (TP and TN cost 0). A customer is targeted when
proba >= threshold. Thresholds are chosen on VALIDATION only (minimum cost on a
0.01-0.99 grid, ties -> lower threshold) and each chosen threshold is scored
once on TEST.

A per-model script only names its model, its probability file and where its
previous F2 threshold is stored, then calls `run_cli`.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # put src/ on the path when run as a script
from churn.paths import ARTIFACTS_DIR, PLOTS_DIR, PROCESSED_DIR, RESULTS_DIR  # noqa: E402

MODELS = {"logistic_regression": "Logistic Regression", "mlp": "MLP", "xgboost": "XGBoost"}
GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)  # 0.01 ... 0.99
# Sensitivity analysis: C_FP stays at the configured value, C_FN = ratio x C_FP.
SENS_RATIOS = [1, 2, 3, 5, 10, 20]


# ---------------------------------------------------------------- maths

def confusion(y, p, t):
    """(tn, fp, fn, tp) when customers with proba >= t are targeted."""
    y = np.asarray(y)
    pred = np.asarray(p) >= t
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    return tn, fp, fn, tp


def cost_curve(y, p, c_fn, c_fp, grid=GRID):
    """[(threshold, fn, fp, total_cost)] for every grid threshold, ascending."""
    rows = []
    for t in grid:
        _, fp, fn, _ = confusion(y, p, t)
        rows.append((float(t), fn, fp, fn * c_fn + fp * c_fp))
    return rows


def pick_threshold(y, p, c_fn, c_fp, grid=GRID):
    """Minimum-cost threshold; ties go to the lower threshold. Returns (t, cost, curve)."""
    rows = cost_curve(y, p, c_fn, c_fp, grid)
    best = min(rows, key=lambda r: (r[3], r[0]))
    return best[0], best[3], rows


def evaluate(y, p, t, c_fn, c_fp):
    y = np.asarray(y)
    tn, fp, fn, tp = confusion(y, p, t)
    n = len(y)
    rec = tp / (tp + fn) if tp + fn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    f2 = 5 * prec * rec / (4 * prec + rec) if prec + rec else 0.0
    cost = fn * c_fn + fp * c_fp
    nobody = int((y == 1).sum()) * c_fn
    return {
        "threshold": round(float(t), 4), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "recall": rec, "precision": prec, "f1": f1, "f2": f2,
        "accuracy": (tp + tn) / n, "total_cost": float(cost), "cost_per_customer": cost / n,
        "savings_vs_nobody": float(nobody - cost),
        "savings_vs_nobody_pct": (nobody - cost) / nobody if nobody else 0.0,
    }


def sensitivity(yv, pv, yt, pt, c_fp, ratios=SENS_RATIOS):
    """Re-select the threshold on validation for each C_FN/C_FP ratio, score it once on test."""
    pos, neg, n = int((yt == 1).sum()), int((yt == 0).sum()), len(yt)
    out = []
    for ratio in ratios:
        cfn = ratio * c_fp
        t, vcost, _ = pick_threshold(yv, pv, cfn, c_fp)
        r = evaluate(yt, pt, t, cfn, c_fp)
        out.append({
            "c_fn": cfn, "c_fp": c_fp, "ratio": cfn / c_fp, "theoretical_threshold": c_fp / (c_fp + cfn),
            "val_threshold": t, "val_cost": float(vcost),
            "test_cost": r["total_cost"], "test_cost_per_customer": r["cost_per_customer"],
            "test_fn": r["fn"], "test_fp": r["fp"], "test_tp": r["tp"],
            "test_recall": r["recall"], "test_precision": r["precision"],
            "test_cost_nobody": float(pos * cfn), "test_cost_everyone": float(neg * c_fp),
        })
    return out


# ---------------------------------------------------------------- inputs

def load_probs(path):
    """(y_val, p_val, y_test, p_test) from a split,y_true,proba CSV."""
    df = pd.read_csv(path)
    val, test = df[df.split == "val"], df[df.split == "test"]
    return (val.y_true.to_numpy().astype(int), val.proba.to_numpy().astype(float),
            test.y_true.to_numpy().astype(int), test.proba.to_numpy().astype(float))


def f2_from_joblib(path):
    """Previous F2 threshold stored under 'threshold' in a joblib dict."""
    obj = joblib.load(path)
    return float(obj["threshold"]), f"{Path(path).name}:threshold"


def f2_from_json(path):
    """Previous F2 threshold stored under 'threshold' in a metrics JSON."""
    return float(json.loads(Path(path).read_text())["threshold"]), f"{Path(path).name}:threshold"


def cost_args(description):
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--c-fn", type=float, default=500.0, help="cost of a missed churner (FN); placeholder")
    ap.add_argument("--c-fp", type=float, default=100.0, help="cost of an unneeded retention offer (FP); placeholder")
    return ap.parse_args()


def train_class_counts():
    y = pd.read_csv(PROCESSED_DIR / "y_train.csv")["Churn"]
    return int((y == 0).sum()), int((y == 1).sum())


def money(x):
    return f"{x:,.0f}"


# ---------------------------------------------------------------- analysis

def analyse(model, probs_path, f2, c_fn, c_fp):
    """All numbers for one model; returns the dict written to cost_<model>.json."""
    yv, pv, yt, pt = load_probs(probs_path)
    f2_thr, f2_key = f2
    theo = c_fp / (c_fp + c_fn)

    val_opt, val_min_cost, curve = pick_threshold(yv, pv, c_fn, c_fp)
    best = next(r for r in curve if r[0] == val_opt)
    policies = {"0.50": 0.50, "f2": f2_thr, "cost_optimal": val_opt}
    validation = {k: evaluate(yv, pv, t, c_fn, c_fp) for k, t in policies.items()}
    validation["theoretical"] = evaluate(yv, pv, theo, c_fn, c_fp)
    test = {k: evaluate(yt, pt, t, c_fn, c_fp) for k, t in policies.items()}

    n_test, pos, neg = len(yt), int(yt.sum()), int((yt == 0).sum())
    nobody, everyone = pos * c_fn, neg * c_fp
    return {
        "model": model, "c_fn": c_fn, "c_fp": c_fp,
        "theoretical_threshold": theo,
        "val_optimal_threshold": val_opt, "val_min_cost": float(val_min_cost),
        "val_min_fn": best[1], "val_min_fp": best[2],
        "f2_threshold": f2_thr, "f2_threshold_source_key": f2_key,
        "validation": validation, "test": test,
        "baselines": {
            "target_nobody": {"fn": pos, "fp": 0, "total_cost": float(nobody), "cost_per_customer": nobody / n_test},
            "target_everyone": {"fn": 0, "fp": neg, "total_cost": float(everyone),
                                "cost_per_customer": everyone / n_test, "savings_vs_nobody": float(nobody - everyone)},
        },
        "test_roc_auc": roc_auc_score(yt, pt), "test_pr_auc": average_precision_score(yt, pt),
        "n_val": int(len(yv)), "n_test": n_test, "val_positives": int(yv.sum()),
        "test_positives": pos, "test_negatives": neg,
        "sensitivity": sensitivity(yv, pv, yt, pt, c_fp),
        "val_cost_curve": [{"threshold": r[0], "fn": r[1], "fp": r[2], "cost": r[3]} for r in curve],
    }


def plot_cost_curve(o, title, out_png):
    curve = o["val_cost_curve"]
    t, c = [r["threshold"] for r in curve], [r["cost"] for r in curve]
    v = o["validation"]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(t, c, color="#2a6fdb", lw=2, label="Validation total cost")
    ax.axvline(o["val_optimal_threshold"], color="#d1495b", lw=1.5,
               label=f"Val cost-optimal = {o['val_optimal_threshold']:.2f} (cost {money(o['val_min_cost'])})")
    ax.axvline(0.50, color="#555555", ls="--", lw=1.2, label=f"0.50 (cost {money(v['0.50']['total_cost'])})")
    ax.axvline(o["theoretical_threshold"], color="#2e933c", ls=":", lw=1.8,
               label=f"Theoretical C_FP/(C_FP+C_FN) = {o['theoretical_threshold']:.4f}")
    ax.axvline(o["f2_threshold"], color="#e8a33d", ls="-.", lw=1.2,
               label=f"Previous F2 = {o['f2_threshold']:.2f} (cost {money(v['f2']['total_cost'])})")
    ax.scatter([o["val_optimal_threshold"]], [o["val_min_cost"]], color="#d1495b", zorder=5)
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel(f"Total cost (FN x {o['c_fn']:g} + FP x {o['c_fp']:g})")
    ax.set_title(f"{title}: validation cost vs threshold (n={o['n_val']})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def write_report(o, title, model_note, out_md):
    model = o["model"]
    c_fn, c_fp, theo = o["c_fn"], o["c_fp"], o["theoretical_threshold"]
    V, T, B = o["validation"], o["test"], o["baselines"]
    n_v, n_t, pos, neg = o["n_val"], o["n_test"], o["test_positives"], o["test_negatives"]
    val_opt, f2_thr = o["val_optimal_threshold"], o["f2_threshold"]
    co, d5, f2r = T["cost_optimal"], T["0.50"], T["f2"]
    bn, be = B["target_nobody"], B["target_everyone"]
    curve, sens = o["val_cost_curve"], o["sensitivity"]

    L = [f"# {title} – Cost-Sensitive Analysis\n",
         f"Generated by `venv/bin/python src/churn/cost/cost_{model}.py --c-fn {c_fn:g} --c-fp {c_fp:g}` "
         f"(shared logic in `src/churn/cost/core.py`). The model is not retrained: the saved validation/test "
         f"probabilities in `artifacts/{model}_probs.csv` are reused.\n",
         "## Cost Assumptions\n",
         "| Outcome | Cost |\n|---|---:|",
         f"| False negative (churner not targeted, customer lost) | C_FN = {money(c_fn)} |",
         f"| False positive (retention offer to a non-churner) | C_FP = {money(c_fp)} |",
         "| True positive / true negative | 0 |\n",
         f"- Total cost = FN x C_FN + FP x C_FP; cost per customer = total / n. Ratio C_FN / C_FP = {c_fn / c_fp:g}.",
         "- **These defaults are placeholders, not business figures.** C_FN = 500 approximates lost revenue "
         "(~8 months x ~65 average monthly charge); C_FP = 100 approximates a retention offer. Both are set with "
         "`--c-fn` and `--c-fp`.",
         "- Simplification: a targeted churner is assumed to be retained and the offer cost on true churners is "
         "ignored (TP cost 0).\n",
         "## Method (validation-only selection)\n",
         f"- Model: {model_note} Stratified 70/15/15 split, `random_state=42`.",
         f"- Threshold grid 0.01 to 0.99 (step 0.01). On the **validation** split (n={n_v}) FN, FP and cost are "
         "computed at each threshold and the minimum-cost threshold is chosen (ties -> lower threshold).",
         f"- Theoretical Bayes-optimal threshold for *calibrated* probabilities: C_FP / (C_FP + C_FN) = "
         f"{c_fp:g} / ({c_fp:g} + {c_fn:g}) = **{theo:.4f}**. The model was trained with class weighting, which "
         "inflates churn probabilities above the true 26.5% base rate, so the swept threshold can differ from it "
         "until the probabilities are calibrated (see `calibration_report.md`).",
         f"- Three thresholds are scored **once each** on test (n={n_t}): 0.50, the previous F2 threshold "
         f"({f2_thr:.2f}, from `{o['f2_threshold_source_key']}`) and the validation cost-optimal threshold. "
         "Accuracy is reported but never optimised.\n",
         "## Validation Cost Curve\n",
         f"![Validation cost curve](plots/cost_curve_{model}.png)\n",
         "| Threshold (validation) | FN | FP | Total cost | Cost / customer |\n|---|---:|---:|---:|---:|"]
    for k, name in (("0.50", "0.50"), ("f2", f"Previous F2 ({f2_thr:.2f})"),
                    ("cost_optimal", f"**Cost-optimal ({val_opt:.2f})**"), ("theoretical", f"Theoretical ({theo:.4f})")):
        r = V[k]
        L.append(f"| {name} | {r['fn']} | {r['fp']} | {money(r['total_cost'])} | {r['cost_per_customer']:.2f} |")
    L.append(f"\nValidation-optimal threshold: **{val_opt:.2f}**, minimum validation cost **{money(o['val_min_cost'])}** "
             f"({o['val_min_cost'] / n_v:.2f} per customer).\n")

    L += ["## Test Results\n",
          f"Test ROC-AUC = **{o['test_roc_auc']:.4f}**, PR-AUC (average precision) = **{o['test_pr_auc']:.4f}**. "
          f"Positives = {pos}, negatives = {neg}.\n",
          "| Policy | Thr | TN | FP | FN | TP | Recall | Precision | F1 | F2 | Accuracy | Total cost | Cost / cust. | "
          "Savings vs nobody |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, name in (("0.50", "Default 0.50"), ("f2", "Previous F2"), ("cost_optimal", "**Cost-optimal (val)**")):
        r = T[k]
        L.append(f"| {name} | {r['threshold']:.2f} | {r['tn']} | {r['fp']} | {r['fn']} | {r['tp']} | {r['recall']:.3f} | "
                 f"{r['precision']:.3f} | {r['f1']:.3f} | {r['f2']:.3f} | {r['accuracy']:.3f} | {money(r['total_cost'])} | "
                 f"{r['cost_per_customer']:.2f} | {money(r['savings_vs_nobody'])} ({r['savings_vs_nobody_pct']:.1%}) |")
    L.append(f"| Baseline: target nobody | – | {neg} | 0 | {pos} | 0 | 0.000 | – | – | – | {neg / n_t:.3f} | "
             f"{money(bn['total_cost'])} | {bn['cost_per_customer']:.2f} | 0 (0.0%) |")
    L.append(f"| Baseline: target everyone | – | 0 | {neg} | 0 | {pos} | 1.000 | {pos / n_t:.3f} | – | – | {pos / n_t:.3f} | "
             f"{money(be['total_cost'])} | {be['cost_per_customer']:.2f} | {money(be['savings_vs_nobody'])} "
             f"({be['savings_vs_nobody'] / bn['total_cost']:.1%}) |\n")

    L += ["## Sensitivity to Cost Ratio\n",
          f"C_FP = {money(c_fp)} fixed, C_FN = ratio x C_FP. For each ratio the threshold is re-selected on validation "
          "by minimum cost, then scored once on test.\n",
          "| C_FN | Ratio | Theoretical thr | Val-selected thr | Test cost | Cost / cust. | Test FN | Test FP | "
          "Test recall | Test precision | Target-nobody cost | Target-everyone cost |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in sens:
        L.append(f"| {money(s['c_fn'])} | {s['ratio']:g} | {s['theoretical_threshold']:.3f} | {s['val_threshold']:.2f} | "
                 f"{money(s['test_cost'])} | {s['test_cost_per_customer']:.2f} | {s['test_fn']} | {s['test_fp']} | "
                 f"{s['test_recall']:.3f} | {s['test_precision']:.3f} | {money(s['test_cost_nobody'])} | "
                 f"{money(s['test_cost_everyone'])} |")
    L.append("")

    neg_tr, pos_tr = train_class_counts()
    w = neg_tr / pos_tr
    odds = theo / (1 - theo) * w
    near = [r for r in curve if r["cost"] <= o["val_min_cost"] * 1.05]
    ties = [r["threshold"] for r in curve if r["cost"] == o["val_min_cost"]]
    obs = [
        f"The validation cost-optimal threshold is **{val_opt:.2f}**, versus the theoretical {theo:.4f}. Class "
        f"weighting multiplies the model's odds by roughly {w:.2f} (train negatives / positives), which puts the "
        f"theoretical threshold at about {odds / (1 + odds):.3f} on the weighted probability scale; the rest of the "
        "gap reflects imperfect calibration and validation noise.",
        f"The validation cost curve is flat near its minimum: {len(near)} of {len(curve)} grid thresholds "
        f"({min(r['threshold'] for r in near):.2f} to {max(r['threshold'] for r in near):.2f}) are within 5% of the "
        "minimum cost" + (f", and thresholds {', '.join(f'{t:.2f}' for t in ties)} tie exactly (lowest kept)"
                          if len(ties) > 1 else "")
        + f". With only {o['val_positives']} validation churners, the exact optimum is noisy.",
        f"On test, cost is {money(d5['total_cost'])} at 0.50, {money(f2r['total_cost'])} at the previous F2 threshold "
        f"({f2_thr:.2f}) and {money(co['total_cost'])} at the cost-optimal threshold ({val_opt:.2f})."
        + (" The cost-optimal threshold coincides with the F2 threshold at these costs."
           if abs(val_opt - f2_thr) < 1e-9 else ""),
        f"The cost-optimal threshold catches {co['tp']} of {pos} churners (recall {co['recall']:.3f}, precision "
        f"{co['precision']:.3f}) and saves {money(co['savings_vs_nobody'])} ({co['savings_vs_nobody_pct']:.1%}) vs "
        f"targeting nobody and {money(be['total_cost'] - co['total_cost'])} vs targeting everyone. Accuracy is "
        f"{co['accuracy']:.3f} vs {d5['accuracy']:.3f} at 0.50; it is not the objective.",
        f"As C_FN/C_FP rises from {sens[0]['ratio']:g} to {sens[-1]['ratio']:g}, the selected threshold moves "
        f"{' -> '.join(f'{s['val_threshold']:.2f}' for s in sens)} and test recall from {sens[0]['test_recall']:.3f} "
        f"to {sens[-1]['test_recall']:.3f}. The decision is driven by the cost ratio, so the placeholder costs must "
        "be replaced with real estimates before deployment.",
    ]
    L += ["## Observations\n"] + [f"- {x}" for x in obs]
    out_md.write_text("\n".join(L) + "\n")


def run(model, title, model_note, f2_loader, c_fn, c_fp, probs_path=None):
    probs_path = probs_path or ARTIFACTS_DIR / f"{model}_probs.csv"
    out_json = ARTIFACTS_DIR / f"cost_{model}.json"
    out_png = PLOTS_DIR / f"cost_curve_{model}.png"
    out_md = RESULTS_DIR / f"cost_{model}.md"

    o = analyse(model, probs_path, f2_loader(), c_fn, c_fp)
    out_json.write_text(json.dumps(o, indent=2))
    plot_cost_curve(o, title, out_png)
    write_report(o, title, model_note, out_md)

    print(f"{title}: theoretical={o['theoretical_threshold']:.4f} val-optimal={o['val_optimal_threshold']:.2f} "
          f"(val cost {money(o['val_min_cost'])}), F2={o['f2_threshold']:.2f}")
    for k, r in o["test"].items():
        print(f"  TEST {k:>12} thr={r['threshold']:.2f} FN={r['fn']} FP={r['fp']} recall={r['recall']:.3f} "
              f"cost={money(r['total_cost'])}")
    for s in o["sensitivity"]:
        print(f"  SENS ratio={s['ratio']:g} thr={s['val_threshold']:.2f} test_cost={money(s['test_cost'])}")
    print(f"  wrote {out_json.name}, {out_png.name}, {out_md.name}")
    return o


def run_cli(model, title, model_note, f2_loader, description=None):
    args = cost_args(description or f"Cost-sensitive threshold analysis for {title}.")
    return run(model, title, model_note, f2_loader, args.c_fn, args.c_fp)
