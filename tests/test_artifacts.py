"""Checks on the trained artifacts (run `python scripts/run_pipeline.py` first)."""
import joblib
import numpy as np
import pandas as pd
import pytest

from kidneycare import config as C

pytestmark = pytest.mark.skipif(not C.BEST_MODEL_PATH.exists(), reason="pipeline not run yet")


def test_model_bundle_predicts_examples():
    bundle = joblib.load(C.BEST_MODEL_PATH)
    pipe, feats = bundle["pipeline"], bundle["features"]
    assert len(feats) == C.N_SELECTED_FEATURES
    ex = bundle["metadata"]["examples"]
    ckd = pd.DataFrame([ex["CKD example (test set)"]])[feats]
    ok = pd.DataFrame([ex["Not CKD example (test set)"]])[feats]
    for df in (ckd, ok):
        for f in feats:
            if f in C.NUMERIC_FEATURES:
                df[f] = df[f].astype(float)
    assert pipe.predict_proba(ckd)[0, 1] > 0.5
    assert pipe.predict_proba(ok)[0, 1] < 0.5


def test_results_table_complete():
    res = pd.read_csv(C.RESULTS_CSV)
    assert len(res) == 8  # 2 experiments x 4 models
    assert res[["cv_recall_mean", "test_recall", "test_roc_auc"]].notna().all().all()


def test_required_figures_exist():
    for name in ["01_class_distribution", "02_age_histogram", "03_boxplot_creatinine_bp",
                 "04_countplot_categorical", "05_correlation_heatmap", "06_scatter_indicators",
                 "07_feature_importance_permutation", "08_confusion_matrix_deployed",
                 "09_roc_curves_A", "10_model_comparison_A", "11_experiment_A_vs_B",
                 "14_shap_summary"]:
        assert (C.FIG_DIR / f"{name}.png").exists(), name


def test_shap_explains_one_record():
    from kidneycare.explain import ShapExplainer

    bundle = joblib.load(C.BEST_MODEL_PATH)
    exp = ShapExplainer(bundle["pipeline"], bundle["background"], max_background=30)
    x = bundle["background"].iloc[[0]]
    contrib = exp.explain_one(x)
    assert set(contrib["feature"]) == set(bundle["features"])
    proba = bundle["pipeline"].predict_proba(x)[0, 1]
    # SHAP additivity: base + sum(contributions) ~= prediction
    assert np.isclose(contrib.attrs["base_value"] + contrib["contribution"].sum(), proba, atol=0.02)
