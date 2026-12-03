"""Agreement between SHAP explanations and stated churn reasons, with a permutation baseline."""
import numpy as np
import pandas as pd

from churn.explain.reason_map import FEATURE_CATEGORY, UNEXPLAINABLE


def top_positive(shap_row, k=3):
    """Names of the (up to) k features with the largest POSITIVE SHAP values (pushing towards churn)."""
    s = pd.Series(shap_row)
    s = s[s > 0].sort_values(ascending=False, kind="mergesort")
    return list(s.index[:k])


def category_hits(shap_df, categories, k=3, feature_category=FEATURE_CATEGORY):
    """Boolean frame (rows x categories): does any of the row's top-k positive features fall in the category?"""
    hits = pd.DataFrame(False, index=shap_df.index, columns=categories)
    for row, vals in shap_df.iterrows():
        for f in top_positive(vals, k):
            c = feature_category[f]
            if c in hits.columns:
                hits.loc[row, c] = True
    return hits


def agreement(hits, reason_cat):
    """Agreement rate per category and overall, for rows whose reason category is not 'other'.

    hits: output of category_hits; reason_cat: Series (same index) of each row's stated-reason category.
    """
    rc = reason_cat[reason_cat != UNEXPLAINABLE]
    ok = pd.Series([bool(hits.loc[r, c]) for r, c in rc.items()], index=rc.index)
    per = {c: {"n": int((rc == c).sum()), "agree": int(ok[rc == c].sum()),
               "rate": float(ok[rc == c].mean()) if (rc == c).any() else float("nan")} for c in sorted(rc.unique())}
    return {"n": int(len(rc)), "agree": int(ok.sum()), "rate": float(ok.mean()) if len(rc) else float("nan"),
            "per_category": per}


def permutation_test(hits, reason_cat, n_perm=1000, seed=42, exclude=()):
    """Shuffle stated-reason categories among the evaluated churners (category counts are kept).

    Returns the observed result, the permutation mean and the one-sided p-value (1 + #{perm >= observed}) /
    (1 + n_perm), overall and per category. `exclude` drops categories from the overall rate (e.g. categories that
    no feature maps to).
    """
    rc = reason_cat[(reason_cat != UNEXPLAINABLE) & ~reason_cat.isin(exclude)]
    H = hits.loc[rc.index]
    cats = rc.to_numpy()
    M = np.column_stack([H[c].to_numpy() for c in H.columns])
    col = {c: i for i, c in enumerate(H.columns)}
    idx = np.array([col[c] for c in cats])
    rows = np.arange(len(cats))

    def rates(labels_idx):
        ok = M[rows, labels_idx]
        return ok.mean(), {c: ok[labels_idx == col[c]].mean() for c in np.unique(cats)}

    obs_all, obs_cat = rates(idx)
    rng = np.random.default_rng(seed)
    perm_all, perm_cat = np.empty(n_perm), {c: np.empty(n_perm) for c in obs_cat}
    for b in range(n_perm):
        pa, pc = rates(rng.permutation(idx))
        perm_all[b] = pa
        for c in pc:
            perm_cat[c][b] = pc[c]
    pval = lambda obs, perm: float((1 + (perm >= obs - 1e-12).sum()) / (1 + n_perm))  # noqa: E731
    return {"n": int(len(rc)), "observed": float(obs_all), "perm_mean": float(perm_all.mean()),
            "p_value": pval(obs_all, perm_all),
            "per_category": {c: {"n": int((cats == c).sum()), "observed": float(obs_cat[c]),
                                 "perm_mean": float(perm_cat[c].mean()), "p_value": pval(obs_cat[c], perm_cat[c])}
                             for c in obs_cat}}
