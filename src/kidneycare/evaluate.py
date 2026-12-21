"""Experiments A (all features) and B (selected features): CV + hold-out test."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from . import config as C
from .pipeline import build_pipeline, get_models, input_features

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}
METRICS = list(SCORING)

EXPERIMENTS = {
    "A: All features": None,
    "B: Selected features": C.N_SELECTED_FEATURES,
}


def cv_splitter() -> StratifiedKFold:
    return StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)


def test_metrics(pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
        "brier": brier_score_loss(y_test, proba),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def run_experiments(X_train, y_train, X_test, y_test, verbose: bool = True):
    """Run both experiments for all four models.

    Returns
    -------
    results : DataFrame, one row per (experiment, model), with CV mean/std and
              hold-out test metrics, training time and number of features.
    folds   : DataFrame of per-fold CV scores (for stability plots).
    fitted  : dict[(experiment, model)] -> pipeline refit on the full training set.
    """
    rows, fold_rows, fitted = [], [], {}
    for exp_name, k in EXPERIMENTS.items():
        for model_name, model in get_models().items():
            pipe = build_pipeline(model, select_k=k)
            cv = cross_validate(pipe, X_train, y_train, cv=cv_splitter(),
                                scoring=SCORING, return_train_score=False, n_jobs=1)
            for i in range(C.CV_FOLDS):
                fold_rows.append({"experiment": exp_name, "model": model_name, "fold": i + 1,
                                  **{m: cv[f"test_{m}"][i] for m in METRICS}})

            t0 = time.perf_counter()
            final = clone(pipe).fit(X_train, y_train)
            train_time = time.perf_counter() - t0
            fitted[(exp_name, model_name)] = final

            row = {
                "experiment": exp_name,
                "model": model_name,
                "n_features": len(input_features(final)),
                "features_used": ", ".join(input_features(final)) if k else "all 24",
                "train_time_s": round(train_time, 4),
                "cv_fit_time_s": round(float(np.mean(cv["fit_time"])), 4),
            }
            for m in METRICS:
                row[f"cv_{m}_mean"] = float(np.mean(cv[f"test_{m}"]))
                row[f"cv_{m}_std"] = float(np.std(cv[f"test_{m}"]))
            row.update({f"test_{m}": v for m, v in test_metrics(final, X_test, y_test).items()})
            rows.append(row)
            if verbose:
                print(f"[{exp_name:<22}] {model_name:<20} "
                      f"CV recall={row['cv_recall_mean']:.3f}±{row['cv_recall_std']:.3f}  "
                      f"CV F1={row['cv_f1_mean']:.3f}  test recall={row['test_recall']:.3f}  "
                      f"test AUC={row['test_roc_auc']:.3f}")
    return pd.DataFrame(rows), pd.DataFrame(fold_rows), fitted


def rank_models(results: pd.DataFrame, experiment: str) -> pd.DataFrame:
    """Rank by CV recall, then CV F1, then CV ROC-AUC, then lower variance.

    Selection uses cross-validation scores only; the hold-out test set is
    reserved for the final, unbiased report.
    """
    sub = results[results["experiment"] == experiment].copy()
    return sub.sort_values(
        ["cv_recall_mean", "cv_f1_mean", "cv_roc_auc_mean", "cv_f1_std"],
        ascending=[False, False, False, True],
    )


def calibrate(pipe: Pipeline, X_train, y_train) -> Pipeline:
    """Wrap the final estimator with Platt (sigmoid) calibration via 5-fold CV.

    Selection and preprocessing are reused from the fitted pipeline so the
    deployed model asks for exactly the same inputs.
    """
    steps = [(name, step) for name, step in pipe.steps[:-1]]
    Z = Pipeline(steps).transform(X_train)
    model = pipe.named_steps["model"]
    if isinstance(model, CalibratedClassifierCV):  # SVM already wraps SVC for probabilities
        model = model.estimator
    calibrated = CalibratedClassifierCV(clone(model), method="sigmoid", cv=cv_splitter())
    calibrated.fit(Z, y_train)
    return Pipeline(steps + [("model", calibrated)])
