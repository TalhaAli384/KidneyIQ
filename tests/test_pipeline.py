import numpy as np
import pandas as pd
import pytest

from kidneycare import config as C
from kidneycare.data import clean_dataset, load_raw, train_test
from kidneycare.pipeline import RawFeatureSelector, build_pipeline, get_models, raw_feature_of


@pytest.fixture(scope="module")
def split():
    return train_test(clean_dataset(load_raw()))


def test_raw_feature_mapping():
    assert raw_feature_of("cat__htn_yes") == "htn"
    assert raw_feature_of("num__sc") == "sc"
    assert raw_feature_of("cat__pcc_present") == "pcc"
    assert raw_feature_of("cat__pc_normal") == "pc"


def test_selector_uses_only_given_data(split):
    X_tr, _, y_tr, _ = split
    sel = RawFeatureSelector(k=5).fit(X_tr, y_tr)
    assert len(sel.selected_features_) == 5
    assert set(sel.selected_features_) <= set(C.ALL_FEATURES)
    assert list(sel.transform(X_tr).columns) == sel.selected_features_


@pytest.mark.parametrize("name", ["Logistic Regression", "Decision Tree", "Random Forest", "SVM"])
@pytest.mark.parametrize("k", [None, C.N_SELECTED_FEATURES])
def test_every_pipeline_fits_with_missing_values(split, name, k):
    X_tr, X_te, y_tr, y_te = split
    pipe = build_pipeline(get_models()[name], select_k=k).fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]
    assert proba.shape == (len(X_te),)
    assert np.all((proba >= 0) & (proba <= 1))
    assert (pipe.predict(X_te) == y_te).mean() > 0.85


def test_pipeline_handles_all_missing_row(split):
    X_tr, _, y_tr, _ = split
    pipe = build_pipeline(get_models()["Logistic Regression"]).fit(X_tr, y_tr)
    empty = pd.DataFrame([{f: np.nan for f in C.ALL_FEATURES}])
    for f in C.CATEGORICAL_FEATURES:
        empty[f] = empty[f].astype(object)
    assert pipe.predict_proba(empty).shape == (1, 2)
