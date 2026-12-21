"""Explainable AI: permutation importance + SHAP, reported per raw clinical feature."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from . import config as C
from .pipeline import input_features, raw_feature_of, transformed_feature_names


def permutation_importance_df(pipe: Pipeline, X: pd.DataFrame, y: pd.Series,
                              scoring: str = "f1", n_repeats: int = 30) -> pd.DataFrame:
    """Model-agnostic importance: drop in score when a raw feature is shuffled."""
    feats = input_features(pipe)
    res = permutation_importance(pipe, X, y, scoring=scoring, n_repeats=n_repeats,
                                 random_state=C.RANDOM_STATE, n_jobs=1)
    df = pd.DataFrame({
        "feature": X.columns,
        "importance_mean": res.importances_mean,
        "importance_std": res.importances_std,
    })
    df = df[df["feature"].isin(feats)]
    df["label"] = df["feature"].map(C.label)
    return df.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def model_importance_df(pipe: Pipeline) -> pd.DataFrame | None:
    """Built-in importances (trees) or |coefficients| (linear), grouped by raw feature."""
    model = pipe.named_steps["model"]
    base = model
    if hasattr(model, "calibrated_classifiers_"):  # unwrap CalibratedClassifierCV
        base = model.calibrated_classifiers_[0].estimator
    names = transformed_feature_names(pipe)
    if hasattr(base, "feature_importances_"):
        values = base.feature_importances_
    elif hasattr(base, "coef_"):
        values = np.abs(base.coef_).ravel()
    else:
        return None
    s = pd.Series(values, index=[raw_feature_of(n) for n in names]).groupby(level=0).sum()
    df = s.sort_values(ascending=False).rename("importance").reset_index()
    df.columns = ["feature", "importance"]
    df["label"] = df["feature"].map(C.label)
    return df


class ShapExplainer:
    """SHAP explanations for any fitted pipeline.

    The model is explained in the transformed (imputed/encoded/scaled) space,
    using a background sample of training data, and SHAP values of one-hot
    columns are summed back to their raw clinical feature. Output is the
    contribution of each feature to the predicted probability of CKD.
    """

    def __init__(self, pipe: Pipeline, X_background: pd.DataFrame, max_background: int = 100):
        import shap  # imported lazily: heavy dependency

        self.pipe = pipe
        self.features = input_features(pipe)
        self.prep = Pipeline(pipe.steps[:-1])
        self.model = pipe.named_steps["model"]
        self.names = transformed_feature_names(pipe)
        self.raw_names = [raw_feature_of(n) for n in self.names]
        bg = X_background.sample(min(max_background, len(X_background)),
                                 random_state=C.RANDOM_STATE)
        self.background = self.prep.transform(bg)
        masker = shap.maskers.Independent(self.background, max_samples=max_background)
        self.explainer = shap.Explainer(self._f, masker, feature_names=self.names,
                                        algorithm="permutation", seed=C.RANDOM_STATE)

    def _f(self, Z):
        return self.model.predict_proba(Z)[:, 1]

    def shap_values(self, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Return (raw-feature SHAP DataFrame, base values)."""
        Z = self.prep.transform(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            exp = self.explainer(Z, max_evals=max(2 * Z.shape[1] + 1, 200), silent=True)
        values = pd.DataFrame(exp.values, columns=self.names, index=X.index)
        grouped = values.T.groupby(self.raw_names).sum().T
        return grouped[[f for f in self.features if f in grouped.columns]], np.asarray(exp.base_values)

    def explain_one(self, x: pd.DataFrame) -> pd.DataFrame:
        """Per-feature contributions for a single record, sorted by |impact|."""
        sv, base = self.shap_values(x)
        row = sv.iloc[0]
        df = pd.DataFrame({
            "feature": row.index,
            "label": [C.label(f) for f in row.index],
            "value": [x.iloc[0][f] for f in row.index],
            "contribution": row.values,
        })
        df["abs"] = df["contribution"].abs()
        df = df.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)
        df.attrs["base_value"] = float(np.ravel(base)[0])
        return df
