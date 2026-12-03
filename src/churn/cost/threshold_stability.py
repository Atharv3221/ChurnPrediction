"""Threshold stability experiment (flat cost mode).

How much does a threshold swept on validation move when the validation set is resampled, and what does that
do to test cost? For each model and cost ratio (C_FN/C_FP from the flags, plus ratios 2 and 10 at the same C_FP):
  - uncalibrated-swept: re-sweep on each of 1,000 bootstrap resamples of VALIDATION (uncalibrated probabilities);
  - calibrated-swept:   the same on the calibrated probabilities (artifacts/<model>_probs_calibrated.csv);
  - calibrated-textbook: threshold C_FP / (C_FP + C_FN) on the calibrated probabilities. Nothing is fitted on
    validation, so its threshold, and its test cost, have zero spread.
Each chosen threshold is scored on the fixed TEST set. Sweeps use the shared grid and tie rule (core.py).

Writes artifacts/threshold_stability.json and results/plots/threshold_stability.png.

Usage: venv/bin/python src/churn/cost/threshold_stability.py [--c-fn 500] [--c-fp 100]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # put src/ on the path when run as a script
from churn.cost.core import (GRID, MODELS, cost_args, cost_curve, flat_counts_weighted, load_probs,  # noqa: E402
                             pick_from_totals, pick_threshold)
from churn.paths import ARTIFACTS_DIR, PLOTS_DIR  # noqa: E402

N_RESAMPLES = 1000
SEED = 42
EXTRA_RATIOS = [2, 10]
METHODS = {"uncalibrated_swept": "Uncalibrated, swept", "calibrated_swept": "Calibrated, swept",
           "calibrated_textbook": "Calibrated, textbook"}
# Dataviz reference palette slots 1-3 (validated); position within each model group is the second cue.
COLORS = {"uncalibrated_swept": "#2a78d6", "calibrated_swept": "#eb6834", "calibrated_textbook": "#1baf7a"}
OUT_JSON = ARTIFACTS_DIR / "threshold_stability.json"
OUT_PNG = PLOTS_DIR / "threshold_stability.png"


def spread(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "p5": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95))}


def main():
    args = cost_args(__doc__)
    c_fp = args.c_fp
    ratios = [args.c_fn / c_fp] + [r for r in EXTRA_RATIOS if r != args.c_fn / c_fp]

    rng = np.random.default_rng(SEED)
    out = {"c_fn": args.c_fn, "c_fp": c_fp, "ratios": ratios, "n_resamples": N_RESAMPLES, "seed": SEED, "rows": []}
    weights, samples = None, {}
    for key, name in MODELS.items():
        yv, pv, yt, pt = load_probs(ARTIFACTS_DIR / f"{key}_probs.csv")
        yv_c, pv_c, yt_c, pt_c = load_probs(ARTIFACTS_DIR / f"{key}_probs_calibrated.csv")
        assert np.array_equal(yv, yv_c) and np.array_equal(yt, yt_c)
        if weights is None:  # the same validation resamples for every model and method
            idx = rng.integers(0, len(yv), size=(N_RESAMPLES, len(yv)))
            weights = np.stack([np.bincount(i, minlength=len(yv)) for i in idx])
        probs = {"uncalibrated_swept": (pv, pt), "calibrated_swept": (pv_c, pt_c)}
        counts = {m: flat_counts_weighted(yv, p_val, weights) for m, (p_val, _) in probs.items()}
        for ratio in ratios:
            c_fn = ratio * c_fp
            for m, (p_val, p_test) in probs.items():
                fn, fp = counts[m]
                thr, _ = pick_from_totals(fn * c_fn + fp * c_fp)
                test_cost_at = {r[0]: r[3] for r in cost_curve(yt, p_test, c_fn, c_fp)}
                tc = np.array([test_cost_at[float(t)] for t in thr])
                full_t, _, _ = pick_threshold(yv, p_val, c_fn, c_fp)
                samples[(key, ratio, m)] = (thr, tc)
                out["rows"].append({"model": key, "ratio": ratio, "c_fn": c_fn, "c_fp": c_fp, "method": m,
                                    "full_val_threshold": full_t, "full_val_test_cost": test_cost_at[full_t],
                                    "threshold": spread(thr), "test_cost": spread(tc)})
            t_book = c_fp / (c_fp + c_fn)
            tc_book = float(((pt_c < t_book) & (yt == 1)).sum() * c_fn + ((pt_c >= t_book) & (yt == 0)).sum() * c_fp)
            samples[(key, ratio, "calibrated_textbook")] = (np.full(N_RESAMPLES, t_book), np.full(N_RESAMPLES, tc_book))
            out["rows"].append({"model": key, "ratio": ratio, "c_fn": c_fn, "c_fp": c_fp,
                                "method": "calibrated_textbook", "full_val_threshold": t_book,
                                "full_val_test_cost": tc_book,
                                "threshold": spread([t_book] * 2) | {"std": 0.0},
                                "test_cost": spread([tc_book] * 2) | {"std": 0.0}})
        print(f"{name}: done")

    OUT_JSON.write_text(json.dumps(out, indent=2))
    plot(samples, ratios, c_fp)
    for r in out["rows"]:
        if r["ratio"] == ratios[0]:
            print(f"  {r['model']:>20} {r['method']:>20} thr std {r['threshold']['std']:.3f} "
                  f"[{r['threshold']['p5']:.2f}, {r['threshold']['p95']:.2f}] test cost std {r['test_cost']['std']:,.0f}")
    print(f"wrote {OUT_JSON.name}, {OUT_PNG.name}")


def plot(samples, ratios, c_fp):
    fig, axes = plt.subplots(2, len(ratios), figsize=(5.2 * len(ratios), 8.4), squeeze=False)
    width = 0.26
    for j, ratio in enumerate(ratios):
        for row, (what, ylabel) in enumerate(((0, "Chosen threshold"), (1, "Test cost at chosen threshold"))):
            ax = axes[row, j]
            for k, key in enumerate(MODELS):
                for m_i, m in enumerate(METHODS):
                    x = k + (m_i - 1) * width
                    data = samples[(key, ratio, m)][what]
                    if m == "calibrated_textbook":
                        ax.plot([x - width * 0.4, x + width * 0.4], [data[0]] * 2, color=COLORS[m], lw=3)
                        continue
                    bp = ax.boxplot(data, positions=[x], widths=width * 0.8, whis=(5, 95), showfliers=False,
                                    patch_artist=True, medianprops=dict(color="white", lw=1.5))
                    for patch in bp["boxes"]:
                        patch.set(facecolor=COLORS[m], edgecolor=COLORS[m])
                    for part in ("whiskers", "caps"):
                        for line in bp[part]:
                            line.set(color=COLORS[m], lw=1.5)
            ax.set_xticks(range(len(MODELS)), list(MODELS.values()), fontsize=9)
            ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(f"C_FN / C_FP = {ratio:g} (C_FP = {c_fp:g})", loc="left", fontsize=11)
            ax.grid(axis="y", color="#e5e4e0", lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if what == 1:
                ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    handles = [matplotlib.patches.Patch(facecolor=COLORS["uncalibrated_swept"], label=METHODS["uncalibrated_swept"]),
               matplotlib.patches.Patch(facecolor=COLORS["calibrated_swept"], label=METHODS["calibrated_swept"]),
               matplotlib.lines.Line2D([], [], color=COLORS["calibrated_textbook"], lw=3,
                                       label=METHODS["calibrated_textbook"] + " (no spread)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"Threshold stability: {N_RESAMPLES} bootstrap resamples of validation "
                 "(boxes = 25-75%, whiskers = 5-95%)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
