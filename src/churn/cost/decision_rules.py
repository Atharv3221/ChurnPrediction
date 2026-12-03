"""Stage 5: compare decision rules under the flat or the per-customer (CLTV) cost model.

Rules (anything tuned is tuned on VALIDATION; every rule is scored once on TEST):
  a) global threshold swept on validation (grid 0.01-0.99, ties -> lower), uncalibrated probabilities;
  b) per-customer Bayes rule, contact if p_i > c_offer / (accept_rate * v_i)  (flat: p > C_FP / (C_FP + C_FN)),
     with the calibrated probabilities (artifacts/<model>_probs_calibrated.csv) and, for contrast, uncalibrated;
  c) baselines: contact nobody, contact everyone, top-k% by risk (k = 10, 20, 30).
Plus: paired bootstrap on test of (a) vs (b-calibrated), cost sensitivity, and (cltv mode) EMPC.

Writes artifacts/decision_rules_<mode>.json; results/cltv_cost_report.md is built from it by
src/churn/reporting/cltv_report.py.

Usage: venv/bin/python src/churn/cost/decision_rules.py --cost-mode cltv [--c-offer 100] [--accept-rate 0.3]
       venv/bin/python src/churn/cost/decision_rules.py --cost-mode flat [--c-fn 500] [--c-fp 100]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # put src/ on the path when run as a script
from churn.cost.core import (MODELS, SENS_RATIOS, CostModel, budget_contact, cost_args, load_cltv,  # noqa: E402
                             load_probs, pick_from_totals, summarise, sweep_totals)
from churn.cost.empc import PAPER_PARAMS, empc  # noqa: E402
from churn.paths import ARTIFACTS_DIR  # noqa: E402

N_BOOT = 5000
SEED = 42
TOP_K = [10, 20, 30]
SENS_ACCEPT = [0.1, 0.2, 0.3, 0.5]
SENS_OFFER = [50, 100, 200]
EMPC_BETA_STRENGTH = 20  # project EMPC: gamma ~ Beta(20 a, 20 (1 - a)), mean = accept_rate (a = 0.3 -> Beta(6, 14))


def out_path(mode):
    return ARTIFACTS_DIR / f"decision_rules_{mode}.json"


def load_model(key):
    yv, pv, yt, pt = load_probs(ARTIFACTS_DIR / f"{key}_probs.csv")
    yv_c, pv_c, yt_c, pt_c = load_probs(ARTIFACTS_DIR / f"{key}_probs_calibrated.csv")
    if not (np.array_equal(yv, yv_c) and np.array_equal(yt, yt_c)):
        raise SystemExit(f"{key}: calibrated and uncalibrated probability files are not aligned")
    vv, _ = load_cltv("val", yv)
    vt, _ = load_cltv("test", yt)
    return {"yv": yv, "pv": pv, "pv_cal": pv_c, "vv": vv, "yt": yt, "pt": pt, "pt_cal": pt_c, "vt": vt}


def top_k_contact(p, k):
    """Top k% of customers by risk (core.budget_contact)."""
    return budget_contact(p, int(round(len(p) * k / 100)))


def decisions(cm, d):
    """Contact vectors on validation and test for every rule, plus the swept threshold of rule (a)."""
    cc, cs = cm.contact_skip_costs(d["yv"], d["vv"])
    t_a, _ = pick_from_totals(sweep_totals(d["pv"], cc, cs))
    out = {}
    for split, y, p, pc, v in (("val", d["yv"], d["pv"], d["pv_cal"], d["vv"]),
                               ("test", d["yt"], d["pt"], d["pt_cal"], d["vt"])):
        n = len(y)
        rules = {"a_global_threshold": p >= t_a,
                 "b_bayes_calibrated": cm.bayes_contact(pc, v),
                 "b_bayes_uncalibrated": cm.bayes_contact(p, v),
                 "nobody": np.zeros(n, bool), "everyone": np.ones(n, bool)}
        for k in TOP_K:
            rules[f"top_{k}pct"] = top_k_contact(p, k)
        out[split] = rules
    return t_a, out


def evaluate_rules(cm, d, contact):
    res = {}
    for split, y, v in (("val", d["yv"], d["vv"]), ("test", d["yt"], d["vt"])):
        nobody = float(cm.costs(y, np.zeros(len(y), bool), v).sum())
        res[split] = {}
        for rule, c in contact[split].items():
            s = summarise(y, c, cm.costs(y, c, v), v, cm.retained_share())
            s["net_saving"] = nobody - s["total_cost"]
            res[split][rule] = s
    return res


def paired_bootstrap(cost_a, cost_b, idx):
    diff = cost_a[idx].sum(axis=1) - cost_b[idx].sum(axis=1)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"observed": float(cost_a.sum() - cost_b.sum()), "ci_low": float(lo), "ci_high": float(hi),
            "significant": bool(not (lo <= 0 <= hi)), "share_first_costlier": float((diff > 0).mean())}


def rule_costs_test(cm, d):
    """Per-customer test costs of rule (a) and both (b) rules under cost model cm."""
    t_a, contact = decisions(cm, d)
    y, v = d["yt"], d["vt"]
    return t_a, {r: cm.costs(y, contact["test"][r], v)
                 for r in ("a_global_threshold", "b_bayes_calibrated", "b_bayes_uncalibrated")}


def sensitivity(cm, d, idx):
    if cm.mode == "cltv":
        grid = [CostModel("cltv", c_offer=o, accept_rate=a) for a in SENS_ACCEPT for o in SENS_OFFER]
    else:
        grid = [CostModel("flat", c_fn=r * cm.c_fp, c_fp=cm.c_fp) for r in SENS_RATIOS]
    rows = []
    for m in grid:
        t_a, costs = rule_costs_test(m, d)
        bs = paired_bootstrap(costs["a_global_threshold"], costs["b_bayes_calibrated"], idx)
        nobody = float(m.costs(d["yt"], np.zeros(len(d["yt"]), bool), d["vt"]).sum())
        rows.append({"c_offer": m.c_offer, "accept_rate": m.accept_rate, "c_fn": m.c_fn, "c_fp": m.c_fp,
                     "a_threshold": t_a, "nobody_cost": nobody,
                     **{f"{r}_cost": float(c.sum()) for r, c in costs.items()},
                     "gap_a_minus_b_cal": bs["observed"], "gap_ci_low": bs["ci_low"], "gap_ci_high": bs["ci_high"],
                     "gap_significant": bs["significant"]})
    return rows


def empc_block(cm, d):
    out = {}
    for split, y, p, v in (("val", d["yv"], d["pv"], d["vv"]), ("test", d["yt"], d["pt"], d["vt"])):
        a = cm.accept_rate
        project = {"clv": float(v.mean()), "d": 0.0, "f": cm.c_offer,
                   "alpha": EMPC_BETA_STRENGTH * a, "beta": EMPC_BETA_STRENGTH * (1 - a)}
        e_paper, eta_paper = empc(y, p, **PAPER_PARAMS)
        e_proj, eta_proj = empc(y, p, **project)
        out[split] = {"paper": {"empc": e_paper, "eta": eta_paper, "params": PAPER_PARAMS},
                      "project": {"empc": e_proj, "eta": eta_proj, "params": project}}
    return out


def main():
    args = cost_args(__doc__)
    cm = CostModel.from_args(args)
    rng = np.random.default_rng(SEED)
    results, idx = {}, None
    for key, name in MODELS.items():
        d = load_model(key)
        if idx is None:
            idx = rng.integers(0, len(d["yt"]), size=(N_BOOT, len(d["yt"])))
        t_a, contact = decisions(cm, d)
        rules = evaluate_rules(cm, d, contact)
        y, v = d["yt"], d["vt"]
        tc = {r: cm.costs(y, contact["test"][r], v) for r in contact["test"]}
        r = {"a_threshold": t_a, "rules": rules,
             "bootstrap": {"a_vs_b_calibrated": paired_bootstrap(tc["a_global_threshold"], tc["b_bayes_calibrated"], idx),
                           "b_uncalibrated_vs_b_calibrated": paired_bootstrap(tc["b_bayes_uncalibrated"],
                                                                              tc["b_bayes_calibrated"], idx)},
             "sensitivity": sensitivity(cm, d, idx)}
        if cm.mode == "cltv":
            r["empc"] = empc_block(cm, d)
            thr = cm.bayes_threshold(v)
            r["bayes_threshold_test"] = {"min": float(thr.min()), "median": float(np.median(thr)),
                                         "max": float(thr.max())}
        else:
            base = json.loads((ARTIFACTS_DIR / f"cost_{key}.json").read_text())
            same = (base["c_fn"], base["c_fp"]) == (cm.c_fn, cm.c_fp)
            r["matches_flat_baseline"] = (not same) or (
                base["val_optimal_threshold"] == t_a
                and base["test"]["cost_optimal"]["total_cost"] == rules["test"]["a_global_threshold"]["total_cost"])
            if not r["matches_flat_baseline"]:
                raise SystemExit(f"{key}: flat rule (a) does not reproduce cost_{key}.json")
        results[key] = r

        t = rules["test"]
        bs = r["bootstrap"]["a_vs_b_calibrated"]
        print(f"{name} [{cm.label()}]: (a) thr {t_a:.2f} cost {t['a_global_threshold']['total_cost']:,.0f} | "
              f"(b-cal) {t['b_bayes_calibrated']['total_cost']:,.0f} | (b-uncal) "
              f"{t['b_bayes_uncalibrated']['total_cost']:,.0f} | a - b_cal {bs['observed']:+,.0f} "
              f"[{bs['ci_low']:+,.0f}, {bs['ci_high']:+,.0f}]")

    out = {"cost_mode": cm.mode, "c_fn": cm.c_fn, "c_fp": cm.c_fp, "c_offer": cm.c_offer,
           "accept_rate": cm.accept_rate, "label": cm.label(), "n_boot": N_BOOT, "seed": SEED, "top_k": TOP_K,
           "sens_accept": SENS_ACCEPT, "sens_offer": SENS_OFFER, "sens_ratios": SENS_RATIOS,
           "empc_beta_strength": EMPC_BETA_STRENGTH, "models": results}
    if cm.mode == "cltv" and args.offer_frac is not None:
        out["offer_frac"], out["c_offer_source"] = args.offer_frac, args.c_offer_source
    out_path(cm.mode).write_text(json.dumps(out, indent=2))
    print(f"wrote {out_path(cm.mode).name}")


if __name__ == "__main__":
    main()
