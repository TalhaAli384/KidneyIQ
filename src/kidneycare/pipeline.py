"""Leakage-safe preprocessing, feature selection and model pipelines.

Every learned step (imputation, encoding, scaling, feature selection) lives
inside a scikit-learn ``Pipeline`` so it is fitted on training folds only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config as C


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def build_preprocessor(scale: bool = True) -> ColumnTransformer:
    """Median-impute (+scale) numeric columns; mode-impute + one-hot categoricals.

    Columns are picked by dtype so the same preprocessor works on any subset of
    raw features (used after raw-feature selection in Experiment B).
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary",
                                 sparse_output=False)),
    ]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), make_column_selector(dtype_include=np.number)),
            ("cat", Pipeline(cat_steps), make_column_selector(dtype_exclude=np.number)),
        ],
        verbose_feature_names_out=True,
    )


def raw_feature_of(transformed_name: str) -> str:
    """Map a transformed column name (e.g. ``cat__htn_yes``) to its raw feature."""
    name = transformed_name.split("__", 1)[-1]
    for feat in sorted(C.ALL_FEATURES, key=len, reverse=True):
        if name == feat or name.startswith(feat + "_"):
            return feat
    return name


# --------------------------------------------------------------------------- #
# Raw-feature selection (fit inside CV)
# --------------------------------------------------------------------------- #
class RawFeatureSelector(BaseEstimator, TransformerMixin):
    """Select the top-``k`` *raw* clinical features.

    During ``fit`` a temporary preprocessor + Random Forest is trained on the
    data it receives (i.e. only the training fold), importances of one-hot
    columns are summed back to their raw feature, and the ``k`` most important
    raw features are kept. Selecting raw features (rather than encoded columns)
    means the deployed app only needs to ask for those ``k`` inputs.
    """

    def __init__(self, k: int = C.N_SELECTED_FEATURES, random_state: int = C.RANDOM_STATE):
        self.k = k
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y=None):
        X = pd.DataFrame(X)
        prep = build_preprocessor(scale=False)
        Z = prep.fit_transform(X)
        rf = RandomForestClassifier(
            n_estimators=300, random_state=self.random_state, n_jobs=-1
        ).fit(Z, y)
        names = prep.get_feature_names_out()
        scores: dict[str, float] = {}
        for name, imp in zip(names, rf.feature_importances_):
            raw = raw_feature_of(name)
            scores[raw] = scores.get(raw, 0.0) + float(imp)
        ranking = pd.Series(scores).reindex(X.columns).fillna(0.0)
        ranking = ranking.sort_values(ascending=False)
        self.feature_scores_ = ranking
        self.selected_features_ = ranking.index[: self.k].tolist()
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.selected_features_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.selected_features_, dtype=object)


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest", "SVM"]


def get_models() -> dict[str, BaseEstimator]:
    """The four algorithms compared in the study."""
    rs = C.RANDOM_STATE
    return {
        # default L2 regularisation strength (C = 1.0)
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=rs),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=3, random_state=rs),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=1,
                                                random_state=rs, n_jobs=-1),
        # SVC has no native probabilities: Platt scaling via internal 5-fold CV
        # (the scikit-learn recommended replacement for SVC(probability=True)).
        "SVM": CalibratedClassifierCV(SVC(kernel="rbf", C=1.0, gamma="scale", random_state=rs),
                                      method="sigmoid", cv=5, ensemble=False),
    }


def build_pipeline(model: BaseEstimator, select_k: int | None = None) -> Pipeline:
    """Full pipeline: [optional raw-feature selection] -> preprocessing -> model."""
    steps = []
    if select_k is not None:
        steps.append(("select", RawFeatureSelector(k=select_k)))
    steps.append(("prep", build_preprocessor(scale=True)))
    steps.append(("model", clone(model)))
    return Pipeline(steps)


def input_features(pipeline: Pipeline) -> list[str]:
    """Raw features a fitted pipeline actually uses."""
    if "select" in pipeline.named_steps:
        return list(pipeline.named_steps["select"].selected_features_)
    return list(C.ALL_FEATURES)


def transformed_feature_names(pipeline: Pipeline) -> list[str]:
    return list(pipeline.named_steps["prep"].get_feature_names_out())
