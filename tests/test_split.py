"""The train/val/test split must not share any customer rows."""
import pandas as pd
import pytest

from churn.features import build_xy, split_data
from churn.paths import CLEAN_DATA, PROCESSED_DIR


@pytest.fixture(scope="module")
def splits():
    if not CLEAN_DATA.exists():
        pytest.skip("data/interim/data_clean.csv missing; run eda.py first")
    df = pd.read_csv(CLEAN_DATA)
    X, y = build_xy(df)
    return df, split_data(X, y)


def test_no_row_overlap_between_splits(splits):
    df, (X_tr, X_va, X_te, y_tr, y_va, y_te) = splits
    tr, va, te = set(X_tr.index), set(X_va.index), set(X_te.index)
    assert not tr & va
    assert not tr & te
    assert not va & te
    assert tr | va | te == set(df.index)
    # Same customers, not just same positions: customerID is unique and also disjoint.
    ids = {name: set(df.loc[list(idx), "customerID"]) for name, idx in (("tr", tr), ("va", va), ("te", te))}
    assert not ids["tr"] & ids["va"] and not ids["tr"] & ids["te"] and not ids["va"] & ids["te"]
    # X and y stay aligned.
    for X, y in ((X_tr, y_tr), (X_va, y_va), (X_te, y_te)):
        assert X.index.equals(y.index)


def test_split_sizes_and_stratification(splits):
    df, (X_tr, X_va, X_te, y_tr, y_va, y_te) = splits
    assert (len(X_tr), len(X_va), len(X_te)) == (4929, 1057, 1057)
    rate = (df["Churn"] == "Yes").mean()
    for y in (y_tr, y_va, y_te):
        assert y.mean() == pytest.approx(rate, abs=0.005)


def test_processed_files_match_split(splits):
    _, (X_tr, X_va, X_te, y_tr, y_va, y_te) = splits
    for name, X, y in (("train", X_tr, y_tr), ("val", X_va, y_va), ("test", X_te, y_te)):
        path = PROCESSED_DIR / f"y_{name}.csv"
        if not path.exists():
            pytest.skip("data/processed missing; run features.py first")
        saved = pd.read_csv(path)["Churn"].to_numpy()
        assert (saved == y.to_numpy()).all()
        raw = pd.read_csv(PROCESSED_DIR / f"X_{name}_raw.csv")
        pd.testing.assert_frame_equal(raw, X.reset_index(drop=True), check_dtype=False)
