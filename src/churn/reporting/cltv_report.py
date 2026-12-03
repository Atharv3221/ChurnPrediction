"""Build results/cltv_cost_report.md (Stage 5) and the cost-vs-contacted plot.

Reads artifacts/cltv_join.json, decision_rules_{cltv,flat}.json, threshold_stability.json and cost_<model>.json
(written by cltv_data.py, decision_rules.py, threshold_stability.py and the flat cost scripts). Nothing is
recomputed here except the cost-vs-contacted curves, which use the shared cost model in core.py.

Usage: venv/bin/python src/churn/reporting/cltv_report.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # put src/ on the path when run as a script
from churn.cost.core import MODELS, CostModel, load_cltv, load_probs  # noqa: E402
from churn.paths import ARTIFACTS_DIR, CLTV_JOIN, PLOTS_DIR, RESULTS_DIR  # noqa: E402

OUT_MD = RESULTS_DIR / "cltv_cost_report.md"
OUT_PNG = PLOTS_DIR / "cltv_cost_vs_contacted.png"
RULES = {"a_global_threshold": "(a) Global threshold, swept on val",
         "b_bayes_calibrated": "(b) Per-customer Bayes, calibrated",
         "b_bayes_uncalibrated": "(b) Per-customer Bayes, uncalibrated",
         "top_10pct": "(c) Top 10% by risk", "top_20pct": "(c) Top 20% by risk", "top_30pct": "(c) Top 30% by risk",
         "everyone": "(c) Contact everyone", "nobody": "(c) Contact nobody"}
STAB_METHODS = {"uncalibrated_swept": "Uncalibrated, swept", "calibrated_swept": "Calibrated, swept",
                "calibrated_textbook": "Calibrated, textbook"}
# Dataviz reference palette slots 1-4 (validated light mode) + distinct marker shapes.
MARK = {"a_global_threshold": ("#2a78d6", "o"), "b_bayes_calibrated": ("#eb6834", "D"),
        "b_bayes_uncalibrated": ("#1baf7a", "s"), "top_k": ("#eda100", "^")}


def load(name):
    return json.loads((ARTIFACTS_DIR / name).read_text())


def money(x):
    return f"{x:,.0f}"


def plot_cost_vs_contacted(cl):
    cm = CostModel("cltv", c_offer=cl["c_offer"], accept_rate=cl["accept_rate"])
    fig, axes = plt.subplots(1, len(MODELS), figsize=(5.2 * len(MODELS), 4.8), sharey=True)
    for ax, (key, name) in zip(axes, MODELS.items()):
        _, _, yt, pt = load_probs(ARTIFACTS_DIR / f"{key}_probs.csv")
        vt, _ = load_cltv("test", yt)
        order = np.argsort(-pt, kind="mergesort")
        skip = cm.costs(yt, np.zeros(len(yt), bool), vt)
        delta = (cm.costs(yt, np.ones(len(yt), bool), vt) - skip)[order]
        curve = skip.sum() + np.r_[0.0, np.cumsum(delta)]          # cost when the k riskiest are contacted
        ax.plot(np.arange(len(curve)), curve, color="#52514e", lw=2, label="Contact the k riskiest (uncalibrated rank)")
        best_k = int(np.argmin(curve))
        ax.axvline(best_k, color="#9a9994", lw=1, ls=":")
        test = cl["models"][key]["rules"]["test"]
        for rule, label in (("a_global_threshold", "(a) global threshold"),
                            ("b_bayes_calibrated", "(b) Bayes, calibrated"),
                            ("b_bayes_uncalibrated", "(b) Bayes, uncalibrated")):
            color, marker = MARK[rule]
            ax.scatter(test[rule]["n_contacted"], test[rule]["total_cost"], s=70, color=color, marker=marker,
                       edgecolor="white", linewidth=1.5, zorder=5, label=label)
        color, marker = MARK["top_k"]
        ks = [test[f"top_{k}pct"] for k in cl["top_k"]]
        ax.scatter([s["n_contacted"] for s in ks], [s["total_cost"] for s in ks], s=60, color=color, marker=marker,
                   edgecolor="white", linewidth=1.5, zorder=5, label="(c) top 10/20/30%")
        ax.set_title(f"{name} (test, n={len(yt)})", loc="left", fontsize=11)
        ax.set_xlabel("Customers contacted")
        ax.text(best_k - 12, 0.97, f"in-hindsight\nminimum, k = {best_k}", transform=ax.get_xaxis_transform(),
                ha="right", va="top", fontsize=8, color="#52514e")
        ax.grid(color="#e5e4e0", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Total expected cost (CLTV model)")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle(f"Cost vs number of customers contacted (c_offer = {cl['c_offer']:g}, "
                 f"accept_rate = {cl['accept_rate']:g}; both assumptions)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(OUT_PNG, dpi=120)
    plt.close(fig)


def main():
    join, cl, fl, st = load(CLTV_JOIN.name), load("decision_rules_cltv.json"), load("decision_rules_flat.json"), \
        load("threshold_stability.json")
    plot_cost_vs_contacted(cl)
    c_offer, a = cl["c_offer"], cl["accept_rate"]
    M = cl["models"]
    L = ["# Stage 5 – Per-Customer Costs from CLTV\n",
         "Generated by `src/churn/reporting/cltv_report.py` from the outputs of `cltv_data.py`, `decision_rules.py` "
         f"(`--cost-mode cltv --c-offer {c_offer:g} --accept-rate {a:g}` and `--cost-mode flat --c-fn "
         f"{fl['c_fn']:g} --c-fp {fl['c_fp']:g}`) and `threshold_stability.py`. No model was retrained; the 34 model "
         "features are unchanged.\n",
         "## Cost model\n",
         "> **Assumptions:** c_offer = **{:g}** (cost of one retention offer) and accept_rate = **{:g}** (probability "
         "that a contacted churner accepts and stays) are **assumptions, not measured values**. They are set with "
         "`--c-offer` and `--accept-rate`. CLTV is IBM's per-customer lifetime-value score.\n"
         .format(c_offer, a) + (f"\n> c_offer was set from {cl['c_offer_source']}.\n" if "c_offer_source" in cl else ""),
         "| Outcome for customer i (value v_i = CLTV_i) | Cost |\n|---|---|",
         "| Missed churner (FN) | v_i |",
         "| Contacted churner (TP) | c_offer + (1 - accept_rate) x v_i |",
         "| Contacted non-churner (FP) | c_offer |",
         "| Non-churner left alone (TN) | 0 |\n",
         "Contacting customer i lowers expected cost exactly when p_i x accept_rate x v_i > c_offer, i.e. when "
         "**p_i > c_offer / (accept_rate x v_i)**: a personal threshold that is lower for valuable customers. With the "
         f"defaults the personal thresholds on test range from {M['logistic_regression']['bayes_threshold_test']['min']:.3f} "
         f"to {M['logistic_regression']['bayes_threshold_test']['max']:.3f} (median "
         f"{M['logistic_regression']['bayes_threshold_test']['median']:.3f}). The rule needs *calibrated* "
         "probabilities, so it uses `artifacts/<model>_probs_calibrated.csv` (see `calibration_report.md`).\n",
         "Flat costs (C_FN, C_FP) are kept as the baseline: all flat results elsewhere in `results/` are unchanged.\n"]

    L += ["## Data: CLTV join\n",
          f"- `{join['source']}` joined to the cleaned data by customer ID: **{join['matched']:,} of "
          f"{join['n_clean']:,}** matched ({join['only_in_clean']} only in the project data, {join['only_in_ibm']} only "
          f"in the new file), **{join['label_mismatches']} churn-label mismatches**.",
          "- Only `CLTV` is used, as a cost input. Churn Score, Churn Reason, Churn Label/Value and the geography "
          "columns are not used as model inputs (Churn Score and Churn Reason leak the label). Churn Reason is saved "
          "to `artifacts/churn_reasons.csv` for checking SHAP explanations later.\n",
          "| CLTV | n | Min | 25% | Median | Mean | 75% | Max |\n|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, s in (("All customers", join["cltv"]["all"]), ("Churners", join["cltv"]["churners"]),
                     ("Non-churners", join["cltv"]["non_churners"]),
                     ("Test churners", join["splits"]["test"]["churners"]),
                     ("Test non-churners", join["splits"]["test"]["non_churners"])):
        L.append(f"| {label} | {s['n']:,} | {money(s['min'])} | {money(s['p25'])} | {money(s['median'])} | "
                 f"{money(s['mean'])} | {money(s['p75'])} | {money(s['max'])} |")
    L.append(f"\nChurners have slightly *lower* CLTV than non-churners (median {money(join['cltv']['churners']['median'])}"
             f" vs {money(join['cltv']['non_churners']['median'])}). CLTV is high relative to the offer cost "
             f"(minimum {money(join['cltv']['all']['min'])} vs c_offer {c_offer:g}), which is why the personal "
             "thresholds are low.\n")

    L += ["## Decision rules on test (CLTV costs)\n",
          "Rule (a) is the only rule with a tuned parameter (its threshold, swept on validation with per-customer "
          "costs, same grid and tie rule as before). Rule (b) has nothing to tune. Every rule is scored once on test. "
          "Net saving = cost of contacting nobody - cost of the rule. CLTV saved = accept_rate x CLTV of the "
          "contacted churners (expected value kept).\n"]
    for key, name in MODELS.items():
        t = M[key]["rules"]["test"]
        L.append(f"### {name}\n")
        L.append("| Rule | Total cost | Net saving vs nobody | Recall | Contacted | CLTV saved |\n|---|---:|---:|---:|---:|---:|")
        for rule, label in RULES.items():
            s = t[rule]
            lab = f"{label} (t = {M[key]['a_threshold']:.2f})" if rule == "a_global_threshold" else label
            L.append(f"| {lab} | {money(s['total_cost'])} | {money(s['net_saving'])} | {s['recall']:.3f} | "
                     f"{s['n_contacted']:,} | {money(s['cltv_saved'])} |")
        L.append("")
    L.append(f"![Cost vs customers contacted](plots/{OUT_PNG.name})\n")

    L += ["## Is the per-customer rule better? (paired bootstrap on test)\n",
          f"{cl['n_boot']:,} resamples of the test customers (seed {cl['seed']}). Difference = cost of the first rule "
          "minus cost of the second (positive = the second rule is cheaper). Significant = the 95% CI excludes 0.\n",
          "| Model | Comparison | Difference | 95% CI | Significant | Share of resamples where first is costlier |",
          "|---|---|---:|---|---|---:|"]
    for key, name in MODELS.items():
        for comp, label in (("a_vs_b_calibrated", "(a) global - (b) Bayes calibrated"),
                            ("b_uncalibrated_vs_b_calibrated", "(b) uncalibrated - (b) calibrated")):
            b = M[key]["bootstrap"][comp]
            L.append(f"| {name} | {label} | {b['observed']:+,.0f} | [{b['ci_low']:+,.0f}, {b['ci_high']:+,.0f}] | "
                     f"{'**yes**' if b['significant'] else 'no'} | {b['share_first_costlier']:.1%} |")
    L.append("")

    L += ["## Model choice under CLTV costs (validation)\n",
          "| Model | Val cost, rule (a) | Val cost, rule (b) calibrated | Test cost, rule (a) | Test cost, rule (b) calibrated |",
          "|---|---:|---:|---:|---:|"]
    for key, name in MODELS.items():
        v, t = M[key]["rules"]["val"], M[key]["rules"]["test"]
        L.append(f"| {name} | {money(v['a_global_threshold']['total_cost'])} | "
                 f"{money(v['b_bayes_calibrated']['total_cost'])} | {money(t['a_global_threshold']['total_cost'])} | "
                 f"{money(t['b_bayes_calibrated']['total_cost'])} |")
    best_a = min(MODELS, key=lambda k: M[k]["rules"]["val"]["a_global_threshold"]["total_cost"])
    best_b = min(MODELS, key=lambda k: M[k]["rules"]["val"]["b_bayes_calibrated"]["total_cost"])
    L.append(f"\nLowest validation cost: **{MODELS[best_a]}** under rule (a), **{MODELS[best_b]}** under rule (b). "
             "The spread between models is far smaller than the bootstrap noise above.\n")

    L += ["## Same rules under flat costs (baseline)\n",
          f"Flat costs C_FN = {fl['c_fn']:g}, C_FP = {fl['c_fp']:g}. Rule (b) becomes the textbook threshold "
          "C_FP / (C_FP + C_FN) on calibrated probabilities. Rule (a) reproduces `cost_comparison.md` exactly "
          "(checked by `decision_rules.py`).\n",
          "| Model | (a) cost (t) | (b) calibrated | (b) uncalibrated | (a) - (b cal) | 95% CI | Significant |",
          "|---|---:|---:|---:|---:|---|---|"]
    for key, name in MODELS.items():
        t, b = fl["models"][key]["rules"]["test"], fl["models"][key]["bootstrap"]["a_vs_b_calibrated"]
        L.append(f"| {name} | {money(t['a_global_threshold']['total_cost'])} ({fl['models'][key]['a_threshold']:.2f}) | "
                 f"{money(t['b_bayes_calibrated']['total_cost'])} | {money(t['b_bayes_uncalibrated']['total_cost'])} | "
                 f"{b['observed']:+,.0f} | [{b['ci_low']:+,.0f}, {b['ci_high']:+,.0f}] | "
                 f"{'**yes**' if b['significant'] else 'no'} |")
    L.append("")

    L += ["## Sensitivity to the assumptions\n",
          "For each (accept_rate, c_offer) the rule-(a) threshold is re-swept on validation; both rules are scored on "
          "test. Gap = cost (a) - cost (b calibrated); `*` = 95% bootstrap CI excludes 0.\n"]
    for key, name in MODELS.items():
        rows = M[key]["sensitivity"]
        L.append(f"### {name}\n")
        L.append("| accept_rate | " + " | ".join(f"c_offer = {o:g}" for o in cl["sens_offer"]) + " |")
        L.append("|---:|" + "---|" * len(cl["sens_offer"]))
        for acc in cl["sens_accept"]:
            cells = []
            for o in cl["sens_offer"]:
                r = next(x for x in rows if x["accept_rate"] == acc and x["c_offer"] == o)
                cells.append(f"(a) {money(r['a_global_threshold_cost'])} / (b) {money(r['b_bayes_calibrated_cost'])}: "
                             f"{r['gap_a_minus_b_cal']:+,.0f}" + (" `*`" if r["gap_significant"] else ""))
            L.append(f"| {acc:g} | " + " | ".join(cells) + " |")
        L.append("")
    sens_all = [(k, r) for k in MODELS for r in M[k]["sensitivity"]]
    n_pos = sum(r["gap_a_minus_b_cal"] > 0 for _, r in sens_all)
    sig = [(k, r) for k, r in sens_all if r["gap_significant"]]
    L.append(f"Across {len(sens_all)} (model, accept_rate, c_offer) cases the Bayes rule is cheaper in {n_pos}; the gap "
             f"is significant in {len(sig)}"
             + (": " + "; ".join(f"{MODELS[k]} at accept_rate {r['accept_rate']:g}, c_offer {r['c_offer']:g} "
                                 f"({r['gap_a_minus_b_cal']:+,.0f}, {'Bayes' if r['gap_a_minus_b_cal'] > 0 else 'global'} better)"
                                 for k, r in sig) if sig else "") + ".\n")

    ep = M["logistic_regression"]["empc"]["test"]["project"]["params"]
    L += ["## EMPC (expected maximum profit for churn)\n",
          "EMPC is from T. Verbraken, W. Verbeke and B. Baesens (2013), *A Novel Profit Maximizing Metric for Measuring "
          "Classification Performance of Customer Churn Prediction Models*, IEEE Transactions on Knowledge and Data "
          "Engineering 25(5), 961-973, doi:10.1109/TKDE.2012.50. (The task brief named the authors as Verbraken, "
          "Verdonck & Baesens; the TKDE paper by Verbraken, Verbeke & Baesens is the one that defines EMPC.) "
          "It is the expected profit per customer of a retention campaign that targets the best fraction of customers "
          "for each value of the acceptance probability gamma, averaged over gamma ~ Beta(alpha, beta). Profit at "
          "threshold t: CLV (gamma (1 - delta) - phi) pi0 F0(t) - CLV (delta + phi) pi1 F1(t), with delta = d/CLV, "
          "phi = f/CLV, pi0 = churn rate, and F0, F1 the fractions of churners and non-churners targeted. Implemented "
          "exactly in `src/churn/cost/empc.py` (upper envelope of the per-ROC-point profit lines, integrated with the "
          "Beta CDF). It depends only on the ranking, so uncalibrated scores are used. eta = expected fraction "
          "targeted.\n",
          f"- **Paper defaults:** CLV = 200, d = 10, f = 1, gamma ~ Beta(6, 14).",
          f"- **Project parameters:** CLV = mean CLTV of the split (test {ep['clv']:,.0f}), d = 0, f = c_offer = "
          f"{ep['f']:g}, gamma ~ Beta({ep['alpha']:g}, {ep['beta']:g}) (mean = accept_rate). This is the CLTV cost "
          "model above with one constant CLV for everyone.\n",
          "| Model | EMPC val (paper) | EMPC test (paper) | eta test (paper) | EMPC val (project) | EMPC test (project) | eta test (project) |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for key, name in MODELS.items():
        e = M[key]["empc"]
        L.append(f"| {name} | {e['val']['paper']['empc']:.3f} | {e['test']['paper']['empc']:.3f} | "
                 f"{e['test']['paper']['eta']:.3f} | {e['val']['project']['empc']:.2f} | "
                 f"{e['test']['project']['empc']:.2f} | {e['test']['project']['eta']:.3f} |")
    rank = {p: sorted(MODELS, key=lambda k: -M[k]["empc"]["val"][p]["empc"]) for p in ("paper", "project")}
    flat_sel = min(MODELS, key=lambda k: load(f"cost_{k}.json")["val_min_cost"])
    rel = {}
    for p_ in ("paper", "project"):
        vals = [M[k]["empc"]["val"][p_]["empc"] for k in MODELS]
        rel[p_] = (max(vals) - min(vals), (max(vals) - min(vals)) / max(vals))
    L.append(f"\nRanking by validation EMPC: paper defaults {' > '.join(MODELS[k] for k in rank['paper'])}; project "
             f"parameters {' > '.join(MODELS[k] for k in rank['project'])}. The flat-cost selection is "
             f"{MODELS[flat_sel]}. The gap between the best and worst model is {rel['paper'][0]:.3f} per customer "
             f"({rel['paper'][1]:.1%}) with the paper defaults and {rel['project'][0]:.2f} ({rel['project'][1]:.1%}) "
             "with the project parameters, and the ranking flips between the two parameter sets.\n")

    L += ["## Threshold stability (flat costs)\n",
          f"{st['n_resamples']:,} bootstrap resamples of the **validation** set (seed {st['seed']}); the threshold is "
          "re-swept on each and scored on the fixed test set. The calibrated textbook threshold C_FP/(C_FP+C_FN) uses "
          "no validation data, so it has no spread. Threshold spreads of uncalibrated and calibrated probabilities "
          "are on different probability scales; the **test-cost spread** is the comparable number.\n",
          "| C_FN / C_FP | Model | Method | Threshold (full val) | Threshold std | Threshold 5-95% | Test cost (full val) | "
          "Test cost mean | Test cost std | Test cost 5-95% |",
          "|---:|---|---|---:|---:|---|---:|---:|---:|---|"]
    for ratio in st["ratios"]:
        for key, name in MODELS.items():
            for m, label in STAB_METHODS.items():
                r = next(x for x in st["rows"] if x["ratio"] == ratio and x["model"] == key and x["method"] == m)
                th, tc = r["threshold"], r["test_cost"]
                L.append(f"| {ratio:g} | {name} | {label} | {r['full_val_threshold']:.3f} | {th['std']:.3f} | "
                         f"{th['p5']:.2f}-{th['p95']:.2f} | {money(r['full_val_test_cost'])} | {money(tc['mean'])} | "
                         f"{money(tc['std'])} | {money(tc['p5'])}-{money(tc['p95'])} |")
    L.append("\n![Threshold stability](plots/threshold_stability.png)\n")
    stab = {(r["ratio"], r["model"], r["method"]): r for r in st["rows"]}
    beats = sum(stab[(ra, k, "calibrated_textbook")]["test_cost"]["mean"] <= stab[(ra, k, m)]["test_cost"]["mean"]
                for ra in st["ratios"] for k in MODELS for m in ("uncalibrated_swept", "calibrated_swept"))
    n_cmp = len(st["ratios"]) * len(MODELS) * 2

    # ---- conclusions
    cmp_ab = {k: M[k]["bootstrap"]["a_vs_b_calibrated"] for k in MODELS}
    cmp_cu = {k: M[k]["bootstrap"]["b_uncalibrated_vs_b_calibrated"] for k in MODELS}
    t0 = M["logistic_regression"]["rules"]["test"]
    cheapest = {k: min(M[k]["rules"]["test"], key=lambda r: M[k]["rules"]["test"][r]["total_cost"]) for k in MODELS}
    L += ["## Conclusions\n",
          ("- **The per-customer Bayes rule (calibrated) is the cheapest rule for every model on test.** It beats the "
           "global threshold by " if all(c == "b_bayes_calibrated" for c in cheapest.values()) else
           "- **Per-customer Bayes rule (calibrated) vs the global threshold:** cost difference ")
          + ", ".join(f"{MODELS[k]} {cmp_ab[k]['observed']:+,.0f}" for k in MODELS)
          + (", but **none of these differences is significant** (all 95% CIs include 0)"
             if not any(c["significant"] for c in cmp_ab.values()) else
             "; significant for " + ", ".join(MODELS[k] for k in MODELS if cmp_ab[k]["significant"]))
          + ". The Bayes rule is cheaper in "
          + ", ".join(f"{cmp_ab[k]['share_first_costlier']:.0%}" for k in MODELS)
          + " of resamples. Its practical advantage is that it needs no validation sweep and adapts to new costs "
          "or CLTVs immediately.",
          "- **Calibration is what makes the Bayes rule work**: on uncalibrated probabilities it contacts more "
          "customers and costs "
          + ", ".join(f"{MODELS[k]} {cmp_cu[k]['observed']:+,.0f}"
                      + (" (significant)" if cmp_cu[k]["significant"] else " (not significant)") for k in MODELS)
          + " more than on calibrated ones.",
          f"- **Under these assumptions almost everyone is worth contacting.** CLTV (median "
          f"{money(join['cltv']['all']['median'])}) dwarfs the {c_offer:g} offer, so the personal thresholds are "
          f"{M['logistic_regression']['bayes_threshold_test']['min']:.2f}-{M['logistic_regression']['bayes_threshold_test']['max']:.2f}"
          f" and the best rules contact {min(M[k]['rules']['test']['b_bayes_calibrated']['n_contacted'] for k in MODELS)}-"
          f"{max(M[k]['rules']['test']['a_global_threshold']['n_contacted'] for k in MODELS)} of "
          f"{t0['everyone']['n_contacted']:,} test customers. Contacting everyone is only "
          f"{money(t0['everyone']['total_cost'] - t0['b_bayes_calibrated']['total_cost'])} worse than the LR Bayes rule, "
          "while fixed top-k% campaigns (10-30%) leave most of the saving on the table. The conclusion depends "
          "heavily on accept_rate and c_offer, which are assumptions: see the sensitivity tables.",
          f"- **EMPC does not separate the models** (best-worst gap {rel['paper'][1]:.1%} with the paper "
          f"defaults, {rel['project'][1]:.1%} with the project parameters); "
          + ("the best model by validation EMPC is the same as the flat-cost selection."
             if rank["paper"][0] == flat_sel and rank["project"][0] == flat_sel else
             f"the top model by validation EMPC is {MODELS[rank['paper'][0]]} (paper parameters) and "
             f"{MODELS[rank['project'][0]]} (project parameters), vs {MODELS[flat_sel]} under flat costs, but with "
             "differences this small the choice of model does not change materially."),
          f"- **Threshold stability**: re-sweeping on resampled validation sets moves the threshold a lot (e.g. "
          + ", ".join(f"{MODELS[k]} uncalibrated std {stab[(st['ratios'][0], k, 'uncalibrated_swept')]['threshold']['std']:.3f}"
                      for k in MODELS)
          + f" at ratio {st['ratios'][0]:g}) and with it the test cost. The calibrated textbook threshold has no such "
          f"spread and its test cost is at or below the mean swept test cost in {beats}/{n_cmp} (model, ratio, method) "
          "comparisons.",
          "- Flat costs remain the documented baseline; their results are unchanged."]
    OUT_MD.write_text("\n".join(L) + "\n")
    print(f"wrote {OUT_MD.name}, {OUT_PNG.name}")


if __name__ == "__main__":
    main()
