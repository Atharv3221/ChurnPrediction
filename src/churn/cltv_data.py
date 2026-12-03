"""Join the 33-column IBM release to the project data and extract per-customer CLTV.

Only the CLTV column is taken from the new file, and only as a COST input; the 34 model features are
unchanged and no model is retrained. Churn Score and Churn Reason leak the label and are never features;
Churn Reason is saved separately (artifacts/churn_reasons.csv) to check SHAP explanations later.

Checks (the script stops on any failure):
  - every customer in data_clean.csv matches exactly one row in the new file and vice versa;
  - churn labels agree (Churn vs Churn Label / Churn Value);
  - the reconstructed split matches the saved y_{train,val,test}.csv row by row.

Writes data/processed/cltv_{train,val,test}.csv (customerID, CLTV, Churn; same row order as
X_<split>_*.csv and the *_probs.csv files), artifacts/churn_reasons.csv and artifacts/cltv_join.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # put src/ on the path when run as a script
from churn.features import build_xy, split_data  # noqa: E402
from churn.paths import CHURN_REASONS, CLEAN_DATA, CLTV_JOIN, IBM_33COL_DATA, PROCESSED_DIR  # noqa: E402

KEEP = ["CustomerID", "CLTV", "Churn Label", "Churn Value", "Churn Reason"]


def stats(v):
    v = np.asarray(v, dtype=float)
    return {"n": int(len(v)), "min": float(v.min()), "p25": float(np.percentile(v, 25)),
            "median": float(np.median(v)), "mean": float(v.mean()), "p75": float(np.percentile(v, 75)),
            "max": float(v.max()), "sum": float(v.sum())}


def main():
    clean = pd.read_csv(CLEAN_DATA)
    ibm = pd.read_excel(IBM_33COL_DATA, usecols=KEEP)

    problems = []
    if not clean.customerID.is_unique or not ibm.CustomerID.is_unique:
        problems.append("customer IDs are not unique")
    m = clean[["customerID", "Churn"]].merge(ibm, left_on="customerID", right_on="CustomerID",
                                              how="outer", indicator=True)
    only_clean, only_ibm = int((m._merge == "left_only").sum()), int((m._merge == "right_only").sum())
    if only_clean or only_ibm:
        problems.append(f"{only_clean} customers only in data_clean.csv, {only_ibm} only in the 33-column file")
    both = m[m._merge == "both"]
    label_mismatch = int(((both.Churn == "Yes").astype(int) != both["Churn Value"]).sum()
                         + (both.Churn != both["Churn Label"]).sum())
    if label_mismatch:
        problems.append(f"{label_mismatch} churn label mismatches")
    if both.CLTV.isna().any() or (both.CLTV <= 0).any():
        problems.append("missing or non-positive CLTV values")
    if problems:
        raise SystemExit("CLTV join failed: " + "; ".join(problems))

    # Same row order as data_clean.csv, then the same split as features.py.
    joined = clean[["customerID"]].merge(ibm, left_on="customerID", right_on="CustomerID", how="left")
    X, y = build_xy(clean)
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_data(X, y)

    out = {"source": IBM_33COL_DATA.name, "n_clean": len(clean), "n_ibm": len(ibm), "matched": len(both),
           "only_in_clean": only_clean, "only_in_ibm": only_ibm, "label_mismatches": label_mismatch,
           "columns_used": ["CLTV"], "saved_separately": ["Churn Reason"],
           "never_used": ["Churn Score", "Churn Reason (as a feature)", "Churn Label/Value", "geography columns"],
           "cltv": {"all": stats(joined.CLTV),
                    "churners": stats(joined.CLTV[clean.Churn == "Yes"]),
                    "non_churners": stats(joined.CLTV[clean.Churn == "No"])},
           "splits": {}}
    split_of = pd.Series("", index=clean.index)
    for name, ys in (("train", y_tr), ("val", y_va), ("test", y_te)):
        saved = pd.read_csv(PROCESSED_DIR / f"y_{name}.csv")["Churn"].to_numpy()
        if not np.array_equal(saved, ys.to_numpy()):
            raise SystemExit(f"reconstructed {name} split does not match y_{name}.csv")
        part = joined.loc[ys.index]
        pd.DataFrame({"customerID": part.customerID.to_numpy(), "CLTV": part.CLTV.to_numpy(),
                      "Churn": ys.to_numpy()}).to_csv(PROCESSED_DIR / f"cltv_{name}.csv", index=False)
        split_of[ys.index] = name
        out["splits"][name] = {"all": stats(part.CLTV), "churners": stats(part.CLTV[ys.to_numpy() == 1]),
                               "non_churners": stats(part.CLTV[ys.to_numpy() == 0])}

    reasons = pd.DataFrame({"customerID": joined.customerID, "split": split_of,
                            "churn_reason": joined["Churn Reason"]})
    CHURN_REASONS.parent.mkdir(exist_ok=True)
    reasons.to_csv(CHURN_REASONS, index=False)
    out["churn_reason_counts"] = reasons.churn_reason.value_counts().to_dict()
    CLTV_JOIN.write_text(json.dumps(out, indent=2))

    print(f"Matched {len(both)}/{len(clean)} customers; {label_mismatch} label mismatches.")
    for k in ("all", "churners", "non_churners"):
        s = out["cltv"][k]
        print(f"CLTV {k:>12}: n={s['n']} min={s['min']:.0f} median={s['median']:.0f} mean={s['mean']:.0f} "
              f"max={s['max']:.0f}")
    print(f"wrote cltv_{{train,val,test}}.csv, {CHURN_REASONS.name}, {CLTV_JOIN.name}")


if __name__ == "__main__":
    main()
