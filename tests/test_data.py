import pandas as pd

from kidneycare import config as C
from kidneycare.data import clean_dataset, load_raw, parse_arff, train_test


def test_arff_parses_to_400_rows_25_columns():
    df = parse_arff(C.RAW_ARFF)
    assert df.shape == (400, 25)


def test_clean_dataset_types_and_target():
    report = {}
    df = clean_dataset(load_raw(), report=report)
    assert len(df) == 400
    assert list(df.columns) == C.ALL_FEATURES + [C.TARGET]
    assert set(df[C.TARGET].unique()) == {0, 1}
    assert int(df[C.TARGET].sum()) == 250  # 250 CKD / 150 not CKD per UCI documentation
    for col in C.NUMERIC_FEATURES:
        assert pd.api.types.is_float_dtype(df[col])
    for col in C.CATEGORICAL_FEATURES:
        assert set(df[col].dropna().unique()) <= set(C.CATEGORY_LEVELS[col])
    assert df[C.ALL_FEATURES].isna().any().any()  # missing values preserved for the pipeline


def test_implausible_values_removed():
    df = clean_dataset(load_raw())
    assert df["pot"].max() <= 15
    assert df["sod"].min() >= 100


def test_stratified_split():
    df = clean_dataset(load_raw())
    X_tr, X_te, y_tr, y_te = train_test(df)
    assert len(X_te) == 80 and len(X_tr) == 320
    assert abs(y_tr.mean() - y_te.mean()) < 0.02
    assert set(X_tr.index).isdisjoint(X_te.index)
