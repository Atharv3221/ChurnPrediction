"""Cost regimes and fixed-budget targeting under the per-customer CLTV cost model (no retraining).

1. Cost regimes. c_offer = offer_frac x mean TRAINING-set CLTV for offer_frac in {0.05, 0.10, 0.20, 0.30}, crossed
   with accept_rate in {0.1, 0.2, 0.3, 0.5}. In each setting, rules (a) global threshold swept on validation,
   (b) per-customer Bayes rule on calibrated and (b) on uncalibrated probabilities are scored once on test, with a
   paired bootstrap (5,000 resamples) of cost (a) - cost (b calibrated).
2. Fixed budget. Contact exactly K% of test customers (K = 5, 10, 15, 20, 30), chosen by
   (i) churn probability p or (ii) expected profit p x accept_rate x CLTV - c_offer (calibrated probabilities).
   Profit = cost of contacting nobody - cost of the campaign. Paired bootstrap of profit (ii) - profit (i) in which
   each resample also contacts exactly K% (see budget_bootstrap); with a fixed budget the offer cost cancels from the
   difference, so (ii) - (i) depends on accept_rate and CLTV but not on c_offer.
   Settings: the cost flags given (default c_offer 100, accept_rate 0.3) and offer_frac 0.10 and 0.20.

Nothing is tuned on test: rule (a) is swept on validation; the rankings have no parameters.
Writes artifacts/budget_targeting.json, results/plots/cost_regime_heatmap_<model>.png and
results/plots/budget_targeting_<model>.png. The report is built by src/churn/reporting/budget_report.py.

Usage: venv/bin/python src/churn/cost/budget_targeting.py [--c-offer 100 | --offer-frac F] [--accept-rate 0.3]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # put src/ on the path when run as a script
from churn.cost.core import (MODELS, CostModel, budget_contact, cost_args, offer_from_frac,  # noqa: E402
                             rank_order, summarise, train_mean_cltv)
from churn.cost.decision_rules import decisions, load_model, paired_bootstrap  # noqa: E402
from churn.paths import ARTIFACTS_DIR, PLOTS_DIR  # noqa: E402

N_BOOT = 5000
SEED = 42
OFFER_FRACS = [0.05, 0.10, 0.20, 0.30]
ACCEPT_RATES = [0.1, 0.2, 0.3, 0.5]
BUDGETS = [5, 10, 15, 20, 30]           # % of test customers
BUDGET_OFFER_FRACS = [0.10, 0.20]       # extra budget settings besides the flags
RULES = ["a_global_threshold", "b_bayes_calibrated", "b_bayes_uncalibrated"]
OUT_JSON = ARTIFACTS_DIR / "budget_targeting.json"
# Diverging palette: orange (global threshold cheaper) - neutral grey - blue (per-customer Bayes cheaper).
DIVERGING = LinearSegmentedColormap.from_list("div", ["#eb6834", "#f0efec", "#2a78d6"])
RANK_STYLE = {"risk": ("#2a78d6", "o", "(i) by churn probability"),
              "profit": ("#eb6834", "D", "(ii) by expected profit")}


def regime_cell(cm, d, idx):
    """All three rules in one cost setting, scored on test."""
    _, contact = decisions(cm, d)
    y, v = d["yt"], d["vt"]
    n = len(y)
    nobody = float(cm.costs(y, np.zeros(n, bool), v).sum())
    everyone = float(cm.costs(y, np.ones(n, bool), v).sum())
    out, costs = {}, {}
    for r in RULES:
        c = contact["test"][r]
        costs[r] = cm.costs(y, c, v)
        s = summarise(y, c, costs[r], v, cm.retained_share())
        s["saving_vs_nobody"] = nobody - s["total_cost"]
        s["saving_vs_everyone"] = everyone - s["total_cost"]
        out[r] = s
    return {"c_offer": cm.c_offer, "accept_rate": cm.accept_rate, "nobody_cost": nobody, "everyone_cost": everyone,
            "rules": out, "bootstrap": paired_bootstrap(costs["a_global_threshold"], costs["b_bayes_calibrated"], idx)}


def budget_bootstrap(gain, order_a, order_b, k, weights):
    """Paired bootstrap of profit(ranking a) - profit(ranking b) that keeps the budget fixed.

    In every resample (bootstrap counts `weights`, shape (B, n)) each ranking contacts exactly k resampled customers,
    walking down its own order (a customer drawn several times can fill several slots). Because both campaigns send
    exactly k offers, the offer cost cancels from the difference in every resample, as it does on the full sample.
    """
    def profits(order):
        w = weights[:, order].astype(float)
        before = np.cumsum(w, axis=1) - w                 # slots used before this customer
        taken = np.clip(k - before, 0, w)                 # copies of this customer that fit in the budget
        return taken @ gain[order]
    diff = profits(order_a) - profits(order_b)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"ci_low": float(lo), "ci_high": float(hi), "significant": bool(not (lo <= 0 <= hi)),
            "share_first_better": float((diff > 0).mean())}


def budget_block(cm, d, weights):
    """Both rankings at every budget K, on calibrated test probabilities."""
    y, p, v = d["yt"], d["pt_cal"], d["vt"]
    n = len(y)
    skip = cm.costs(y, np.zeros(n, bool), v)
    nobody = float(skip.sum())
    gain = skip - cm.costs(y, np.ones(n, bool), v)          # realised profit of contacting each customer
    orders = {by: rank_order(p, by, v, cm) for by in RANK_STYLE}
    curves = {by: np.r_[0.0, np.cumsum(gain[o])] for by, o in orders.items()}
    rows = []
    for K in BUDGETS:
        k = int(round(n * K / 100))
        res = {}
        for by in RANK_STYLE:
            c = budget_contact(p, k, by, v, cm)
            s = summarise(y, c, cm.costs(y, c, v), v, cm.retained_share())
            s["profit"] = nobody - s["total_cost"]
            res[by] = s
        bs = {"observed": res["profit"]["profit"] - res["risk"]["profit"],
              **budget_bootstrap(gain, orders["profit"], orders["risk"], k, weights)}
        rows.append({"K_pct": K, "k": k, "risk": res["risk"], "profit": res["profit"], "bootstrap_profit_minus_risk": bs})
    return {"c_offer": cm.c_offer, "accept_rate": cm.accept_rate, "nobody_cost": nobody, "rows": rows,
            "curves": {by: c.tolist() for by, c in curves.items()}}


def plot_heatmaps(regimes, vmax):
    for key, name in MODELS.items():
        grid = np.array([[regimes[key][f"{f:g}|{a:g}"]["bootstrap"]["observed"] for a in ACCEPT_RATES]
                         for f in OFFER_FRACS])
        sig = np.array([[regimes[key][f"{f:g}|{a:g}"]["bootstrap"]["significant"] for a in ACCEPT_RATES]
                        for f in OFFER_FRACS])
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        im = ax.imshow(grid, cmap=DIVERGING, norm=TwoSlopeNorm(0, -vmax, vmax), aspect="auto")
        for i in range(len(OFFER_FRACS)):
            for j in range(len(ACCEPT_RATES)):
                ax.text(j, i, f"{grid[i, j]:+,.0f}" + ("\n*" if sig[i, j] else ""), ha="center", va="center",
                        fontsize=9, color="#0b0b0b", fontweight="bold" if sig[i, j] else "normal")
                if sig[i, j]:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#0b0b0b", lw=2))
        ax.set_xticks(range(len(ACCEPT_RATES)), [f"{a:g}" for a in ACCEPT_RATES])
        ax.set_yticks(range(len(OFFER_FRACS)),
                      [f"{f:g} ({offer_from_frac(f, regimes['_mean_train_cltv']):,.0f})" for f in OFFER_FRACS])
        ax.set_xlabel("accept_rate (assumption)")
        ax.set_ylabel("offer_frac (c_offer)")
        ax.set_title(f"{name}: test cost (a) global threshold - (b) Bayes calibrated\n"
                     "blue = per-customer rule cheaper; * and box = 95% CI excludes 0", loc="left", fontsize=10)
        cb = fig.colorbar(im, ax=ax)
        cb.set_label("Cost difference (a) - (b)")
        cb.formatter = matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}")
        cb.update_ticks()
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / f"cost_regime_heatmap_{key}.png", dpi=130)
        plt.close(fig)


def plot_budgets(budgets, settings):
    for key, name in MODELS.items():
        fig, axes = plt.subplots(1, len(settings), figsize=(5.0 * len(settings), 4.4), squeeze=False)
        for ax, (label, _) in zip(axes[0], settings):
            b = budgets[key][label]
            n = len(b["curves"]["risk"]) - 1
            kmax = int(round(n * max(BUDGETS) / 100))
            xs = np.arange(kmax + 1) / n * 100
            for by, (color, marker, lab) in RANK_STYLE.items():
                ax.plot(xs, b["curves"][by][:kmax + 1], color=color, lw=2, label=lab)
                ax.scatter([r["K_pct"] for r in b["rows"]], [r[by]["profit"] for r in b["rows"]], color=color,
                           marker=marker, s=45, zorder=5, edgecolor="white", linewidth=1.2)
            ax.axhline(0, color="#52514e", lw=1, ls="--", label="Contact nobody (profit 0)")
            ax.set_title(f"{label}: c_offer {b['c_offer']:,.0f}, accept_rate {b['accept_rate']:g}", loc="left",
                         fontsize=10)
            ax.set_xlabel("Budget K (% of test customers contacted)")
            ax.grid(color="#e5e4e0", lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        axes[0][0].set_ylabel("Profit vs contacting nobody (test)")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
        fig.suptitle(f"{name}: fixed-budget targeting on calibrated probabilities", x=0.01, ha="left", fontsize=12)
        fig.tight_layout(rect=(0, 0.08, 1, 0.94))
        fig.savefig(PLOTS_DIR / f"budget_targeting_{key}.png", dpi=120)
        plt.close(fig)


def main():
    args = cost_args(__doc__)
    mean_v = train_mean_cltv()
    rng = np.random.default_rng(SEED)
    data = {key: load_model(key) for key in MODELS}
    n_test = len(next(iter(data.values()))["yt"])
    idx = rng.integers(0, n_test, size=(N_BOOT, n_test))

    regimes = {"_mean_train_cltv": mean_v}
    for key in MODELS:
        regimes[key] = {}
        for f in OFFER_FRACS:
            for a in ACCEPT_RATES:
                cm = CostModel("cltv", c_offer=offer_from_frac(f, mean_v), accept_rate=a)
                regimes[key][f"{f:g}|{a:g}"] = {"offer_frac": f, **regime_cell(cm, data[key], idx)}

    settings = [(f"Flags ({args.c_offer_source})", CostModel("cltv", c_offer=args.c_offer,
                                                              accept_rate=args.accept_rate))]
    settings += [(f"offer_frac {f:g}", CostModel("cltv", c_offer=offer_from_frac(f, mean_v),
                                                 accept_rate=args.accept_rate)) for f in BUDGET_OFFER_FRACS]
    weights = np.stack([np.bincount(i, minlength=n_test) for i in idx])
    budgets = {key: {label: budget_block(cm, data[key], weights) for label, cm in settings} for key in MODELS}

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    vmax = max(abs(regimes[k][c]["bootstrap"]["observed"]) for k in MODELS for c in regimes[k]) or 1.0
    plot_heatmaps(regimes, vmax)
    plot_budgets(budgets, settings)

    out = {"mean_train_cltv": mean_v, "offer_fracs": OFFER_FRACS, "accept_rates": ACCEPT_RATES, "budgets_pct": BUDGETS,
           "n_boot": N_BOOT, "seed": SEED, "n_test": n_test,
           "c_offer_by_frac": {f"{f:g}": offer_from_frac(f, mean_v) for f in OFFER_FRACS + BUDGET_OFFER_FRACS},
           "flags": {"c_offer": args.c_offer, "accept_rate": args.accept_rate, "offer_frac": args.offer_frac,
                     "c_offer_source": args.c_offer_source},
           "settings": [label for label, _ in settings],
           "regimes": {k: v for k, v in regimes.items() if k != "_mean_train_cltv"}, "budget": budgets}
    OUT_JSON.write_text(json.dumps(out, indent=2))

    print(f"mean training CLTV {mean_v:,.2f}; c_offer by offer_frac: "
          + ", ".join(f"{f:g} -> {offer_from_frac(f, mean_v):,.2f}" for f in OFFER_FRACS))
    for key, name in MODELS.items():
        sig = [c for c, r in regimes[key].items() if r["bootstrap"]["significant"]]
        print(f"{name}: significant (a)-(b cal) cells: {sig or 'none'}")
        for label, _ in settings:
            row = " ".join(f"K{r['K_pct']}:{r['bootstrap_profit_minus_risk']['observed']:+,.0f}"
                           + ("*" if r["bootstrap_profit_minus_risk"]["significant"] else "")
                           for r in budgets[key][label]["rows"])
            print(f"   budget [{label}] profit(ii)-profit(i): {row}")
    print(f"wrote {OUT_JSON.name}, cost_regime_heatmap_<model>.png, budget_targeting_<model>.png")


if __name__ == "__main__":
    main()
