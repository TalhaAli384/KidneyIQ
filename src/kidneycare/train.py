"""End-to-end pipeline: data -> EDA figures -> experiments A/B -> XAI -> artifacts.

Run with:  python -m kidneycare.train      (from the project root, src on PYTHONPATH)
       or: python scripts/run_pipeline.py
"""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss

from . import config as C
from .data import build_raw_csv, clean_dataset, load_raw, outlier_summary, train_test
from .evaluate import calibrate, cv_splitter, rank_models, run_experiments
from .explain import ShapExplainer, model_importance_df, permutation_importance_df
from .pipeline import RawFeatureSelector, input_features
from . import viz

EXP_A, EXP_B = "A: All features", "B: Selected features"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def selection_frequency(X_train, y_train) -> pd.Series:
    """How often each raw feature is chosen by the selector across CV folds."""
    counts = pd.Series(0.0, index=C.ALL_FEATURES)
    for tr_idx, _ in cv_splitter().split(X_train, y_train):
        sel = RawFeatureSelector(k=C.N_SELECTED_FEATURES).fit(
            X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        counts[sel.selected_features_] += 1
    return (counts / C.CV_FOLDS).sort_values(ascending=False)


def make_eda_figures(df: pd.DataFrame) -> list[str]:
    figs = {
        "00_missing_values": viz.plot_missing_values(df),
        "01_class_distribution": viz.plot_class_distribution(df),
        "02_age_histogram": viz.plot_age_histogram(df),
        "03_boxplot_creatinine_bp": viz.plot_boxplots(df),
        "04_countplot_categorical": viz.plot_categorical_counts(df),
        "05_correlation_heatmap": viz.plot_correlation_heatmap(df),
        "06_scatter_indicators": viz.plot_scatter(df),
        "06b_key_markers_by_class": viz.plot_feature_by_class(df),
    }
    for name, fig in figs.items():
        viz.save(fig, name)
        plt.close(fig)
    return list(figs)


def input_schema(X_train: pd.DataFrame, features: list[str]) -> dict:
    """Ranges/defaults for the app form, computed from training data only."""
    schema = {}
    for f in features:
        info = dict(C.FEATURE_INFO[f])
        if f in C.NUMERIC_FEATURES:
            s = X_train[f].dropna()
            info.update(type="numeric", min=float(s.min()), max=float(s.max()),
                        median=float(s.median()), p05=float(s.quantile(0.05)),
                        p95=float(s.quantile(0.95)))
        else:
            info.update(type="categorical", levels=C.CATEGORY_LEVELS[f],
                        mode=str(X_train[f].mode().iloc[0]))
        schema[f] = info
    return schema


def write_report(meta: dict, results: pd.DataFrame, data_report: dict,
                 freq: pd.Series, perm: pd.DataFrame, shap_rank: pd.Series) -> None:
    def fmt(r, m):
        return f"{r[f'cv_{m}_mean']:.3f} ± {r[f'cv_{m}_std']:.3f}"

    lines = [
        "# KidneyCare AI — Results Report",
        "",
        f"*Generated automatically on {meta['generated_at']} by `scripts/run_pipeline.py`.*",
        "",
        f"> {C.DISCLAIMER}",
        "",
        "## 1. Data",
        "",
        f"- Source: UCI Machine Learning Repository — Chronic Kidney Disease ({C.UCI_URL})",
        f"- Records: {data_report['rows']} · input features: {len(C.ALL_FEATURES)} "
        f"({len(C.NUMERIC_FEATURES)} numeric, {len(C.CATEGORICAL_FEATURES)} categorical)",
        f"- Class balance: {meta['class_counts']['CKD']} CKD / {meta['class_counts']['Not CKD']} Not CKD",
        f"- Missing cells: {data_report['missing_cells']} "
        f"({100 * data_report['missing_cells'] / (data_report['rows'] * 24):.1f}% of all values)",
        f"- Duplicates removed: {data_report['duplicates_removed']}",
        f"- Physiologically impossible values set to missing: {data_report['implausible_values_set_missing']}",
        f"- Train / test split: {meta['n_train']} / {meta['n_test']} (stratified, seed {C.RANDOM_STATE})",
        "",
        "Imputation (median / most frequent), one-hot encoding, scaling and feature selection "
        "are all fitted inside the scikit-learn pipeline, i.e. on training folds only.",
        "",
        "## 2. Model comparison (5-fold stratified CV on the training set, mean ± SD)",
        "",
        "| Experiment | Model | #Features | Accuracy | Precision | Recall | F1 | ROC-AUC | Train time (s) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in results.iterrows():
        lines.append(
            f"| {r['experiment']} | {r['model']} | {r['n_features']} | {fmt(r, 'accuracy')} | "
            f"{fmt(r, 'precision')} | {fmt(r, 'recall')} | {fmt(r, 'f1')} | {fmt(r, 'roc_auc')} | "
            f"{r['train_time_s']:.3f} |")
    lines += [
        "",
        "## 3. Hold-out test set (unseen during training and model selection)",
        "",
        "| Experiment | Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | FN | FP |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in results.iterrows():
        lines.append(
            f"| {r['experiment']} | {r['model']} | {r['test_accuracy']:.3f} | {r['test_precision']:.3f} | "
            f"{r['test_recall']:.3f} | {r['test_specificity']:.3f} | {r['test_f1']:.3f} | "
            f"{r['test_roc_auc']:.3f} | {r['test_fn']} | {r['test_fp']} |")
    b, a = meta["deployed_model"], meta["best_full_model"]
    lines += [
        "",
        "## 4. Selected models",
        "",
        "Models are ranked by CV recall → CV F1 → CV ROC-AUC → lower F1 variance "
        "(the test set is never used for selection).",
        "",
        f"- **Best model, Experiment A (all 24 features):** {a['model']}",
        f"- **Best model, Experiment B ({C.N_SELECTED_FEATURES} features) — deployed in the app:** {b['model']}",
        f"- Deployed input features: {', '.join(C.label(f) for f in b['features'])}",
        f"- Probability calibration: {b['calibration']}; test Brier score "
        f"{b['brier_calibrated']:.4f} (lower is better; 0 = perfect)",
        "",
        "## 5. Full vs selected features — key finding",
        "",
    ]
    ra = results[(results.experiment == EXP_A) & (results.model == a["model"])].iloc[0]
    rb = results[(results.experiment == EXP_B) & (results.model == b["model"])].iloc[0]
    lines += [
        f"Using only **{rb['n_features']} of 24 features ({rb['n_features'] / 24:.0%})**, the best "
        f"Experiment B model reached CV recall {fmt(rb, 'recall')} and CV F1 {fmt(rb, 'f1')}, compared with "
        f"CV recall {fmt(ra, 'recall')} and CV F1 {fmt(ra, 'f1')} for the best model on all features.",
        "",
        "Feature-selection stability across the 5 CV folds (fraction of folds in which the feature "
        "was among the top-k):",
        "",
        "| Feature | Selected in folds |",
        "|---|---|",
    ]
    for f, v in freq[freq > 0].items():
        lines.append(f"| {C.label(f)} | {v:.0%} |")
    lines += [
        "",
        "## 6. Explainability",
        "",
        "Permutation importance of the deployed model (test set, drop in F1):",
        "",
        "| Feature | Importance |",
        "|---|---|",
    ]
    for _, r in perm.iterrows():
        lines.append(f"| {r['label']} | {r['importance_mean']:.4f} ± {r['importance_std']:.4f} |")
    lines += ["", "Mean |SHAP| value on the test set (impact on predicted CKD probability):", "",
              "| Feature | Mean abs SHAP |", "|---|---|"]
    for f, v in shap_rank.items():
        lines.append(f"| {C.label(f)} | {v:.4f} |")
    lines += [
        "",
        "## 7. Limitations",
        "",
        "- 400 records from a single source (India, 2015); results may not generalise to other "
        "populations or hospitals. Near-perfect scores are typical for this dataset and partly "
        "reflect how clearly separated the two groups are in it; they are not evidence of clinical "
        "readiness.",
        "- Missingness is substantial for some features (e.g. RBC, RBC count, WBC count, sodium, potassium) "
        "and may itself be informative.",
        "- No external validation set; the hold-out test set has only "
        f"{meta['n_test']} records, so each error changes metrics by ~{100 / meta['n_test']:.1f} points.",
        "",
        "## 8. Figures",
        "",
    ]
    for p in sorted(C.FIG_DIR.glob("*.png")):
        lines.append(f"- `reports/visualizations/{p.name}`")
    (C.REPORTS_DIR / "final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> dict:
    t_start = time.time()
    for d in (C.MODELS_DIR, C.REPORTS_DIR, C.FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # ---------------- Data ----------------
    _log("Preparing dataset")
    build_raw_csv()
    data_report: dict = {}
    df = clean_dataset(load_raw(), report=data_report)
    df.to_csv(C.CLEAN_CSV, index=False)
    outlier_summary(df).to_csv(C.REPORTS_DIR / "outlier_summary.csv", index=False)
    _log(f"Cleaned dataset: {data_report}")

    _log("Creating EDA figures")
    make_eda_figures(df)

    X_train, X_test, y_train, y_test = train_test(df)

    # ---------------- Experiments ----------------
    _log("Running Experiment A (all features) and B (selected features)")
    results, folds, fitted = run_experiments(X_train, y_train, X_test, y_test)
    results.to_csv(C.RESULTS_CSV, index=False)
    folds.to_csv(C.CV_FOLDS_CSV, index=False)

    freq = selection_frequency(X_train, y_train)
    freq.rename("selection_frequency").to_csv(C.REPORTS_DIR / "feature_selection_frequency.csv")

    best_a = rank_models(results, EXP_A).iloc[0]["model"]
    best_b = rank_models(results, EXP_B).iloc[0]["model"]
    _log(f"Best (A): {best_a} | Best (B, deployed): {best_b}")

    pipe_a = fitted[(EXP_A, best_a)]
    pipe_b = fitted[(EXP_B, best_b)]
    if isinstance(pipe_b.named_steps["model"], CalibratedClassifierCV):
        # e.g. SVM: probabilities already come from Platt scaling fitted by internal CV
        calibrated_b = pipe_b
        calibration_note = "Platt (sigmoid) scaling, internal 5-fold CV (built into the SVM pipeline)"
    else:
        calibrated_b = calibrate(pipe_b, X_train, y_train)
        calibration_note = "Platt (sigmoid) scaling added after training, 5-fold CV"
    p_raw = pipe_b.predict_proba(X_test)[:, 1]
    p_cal = calibrated_b.predict_proba(X_test)[:, 1]
    features_b = input_features(calibrated_b)

    # ---------------- Model figures ----------------
    _log("Creating model evaluation figures")
    for exp, tag in ((EXP_A, "A"), (EXP_B, "B")):
        for name, fig in {
            f"09_roc_curves_{tag}": viz.plot_roc_curves(fitted, X_test, y_test, exp),
            f"10_model_comparison_{tag}": viz.plot_model_comparison(results, exp),
            f"10_model_comparison_test_{tag}": viz.plot_model_comparison(results, exp, prefix="test"),
        }.items():
            viz.save(fig, name)
            plt.close(fig)
    for name, pipe, title in (
        ("08_confusion_matrix_deployed", calibrated_b,
         f"8 · Confusion matrix — {best_b} ({len(features_b)} features)"),
        ("08_confusion_matrix_full", pipe_a, f"8 · Confusion matrix — {best_a} (all features)"),
    ):
        fig = viz.plot_confusion_matrix(y_test, pipe.predict(X_test), title=title)
        viz.save(fig, name)
        plt.close(fig)
    for name, fig in {
        "11_experiment_A_vs_B": viz.plot_experiment_comparison(results),
        "12_cv_stability": viz.plot_cv_stability(folds),
        "13_feature_selection_frequency": viz.plot_selection_frequency(freq, C.N_SELECTED_FEATURES),
        "16_calibration_curve": viz.plot_calibration(
            y_test, {m: (calibrated_b if m == best_b else fitted[(EXP_B, m)]).predict_proba(X_test)[:, 1]
                     for m in viz.MODEL_COLORS},
            title="Probability calibration — Experiment B models (test set)"),
    }.items():
        viz.save(fig, name)
        plt.close(fig)

    # ---------------- Explainability ----------------
    _log("Computing permutation importance and SHAP values")
    perm = permutation_importance_df(calibrated_b, X_test, y_test)
    perm.to_csv(C.REPORTS_DIR / "permutation_importance.csv", index=False)
    fig = viz.plot_feature_importance(perm, title=f"7 · Feature importance — {best_b} (permutation, test set)")
    viz.save(fig, "07_feature_importance_permutation")
    plt.close(fig)

    perm_full = permutation_importance_df(pipe_a, X_test, y_test)
    perm_full.to_csv(C.REPORTS_DIR / "permutation_importance_full_model.csv", index=False)
    fig = viz.plot_feature_importance(perm_full, title=f"7 · Feature importance — {best_a}, all features")
    viz.save(fig, "07b_feature_importance_full_model")
    plt.close(fig)

    rf_full = fitted[(EXP_A, "Random Forest")]
    imp_rf = model_importance_df(rf_full)
    if imp_rf is not None:
        imp_rf.to_csv(C.REPORTS_DIR / "random_forest_importance.csv", index=False)
        fig = viz.plot_feature_importance(
            imp_rf, value_col="importance", err_col=None,
            title="7 · Random Forest impurity importance (all 24 features)",
            xlabel="Mean decrease in impurity (summed per clinical feature)")
        viz.save(fig, "07c_feature_importance_random_forest")
        plt.close(fig)

    explainer = ShapExplainer(calibrated_b, X_train)
    shap_df, _ = explainer.shap_values(X_test)
    shap_df.to_csv(C.REPORTS_DIR / "shap_values_test.csv")
    shap_rank = shap_df.abs().mean().sort_values(ascending=False)
    fig = viz.plot_shap_summary(shap_df, X_test, title=f"14 · SHAP summary — {best_b} (test set)")
    viz.save(fig, "14_shap_summary")
    plt.close(fig)

    ckd_idx = y_test[y_test == 1].index
    one = X_test.loc[[ckd_idx[0]]]
    contrib = explainer.explain_one(one)
    fig = viz.plot_shap_waterfall(contrib, contrib.attrs["base_value"],
                                  float(calibrated_b.predict_proba(one)[0, 1]))
    viz.save(fig, "15_shap_single_patient")
    plt.close(fig)

    # ---------------- Persist ----------------
    _log("Saving models and metadata")
    complete = X_test[features_b].notna().all(axis=1)
    ckd_ex = y_test[(y_test == 1) & complete].index
    ok_ex = y_test[(y_test == 0) & complete].index
    examples = {
        "CKD example (test set)": X_test.loc[ckd_ex[0], features_b].to_dict(),
        "Not CKD example (test set)": X_test.loc[ok_ex[0], features_b].to_dict(),
    }
    examples = {k: {f: (None if pd.isna(v) else v) for f, v in d.items()} for k, d in examples.items()}

    def summary(exp, model):
        r = results[(results.experiment == exp) & (results.model == model)].iloc[0]
        return {k: (float(v) if isinstance(v, (np.floating, float)) else
                    int(v) if isinstance(v, (np.integer,)) else v) for k, v in r.items()}

    meta = {
        "project": "KidneyCare AI",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "class_counts": {"CKD": int(df[C.TARGET].sum()), "Not CKD": int((1 - df[C.TARGET]).sum())},
        "data_cleaning": data_report,
        "selection_rule": "CV recall -> CV F1 -> CV ROC-AUC -> lower CV F1 SD",
        "deployed_model": {
            "experiment": EXP_B, "model": best_b, "features": features_b,
            "calibration": calibration_note,
            "brier_uncalibrated": float(brier_score_loss(y_test, p_raw)),
            "brier_calibrated": float(brier_score_loss(y_test, p_cal)),
            "metrics": summary(EXP_B, best_b),
        },
        "best_full_model": {"experiment": EXP_A, "model": best_a,
                            "metrics": summary(EXP_A, best_a)},
        "input_schema": input_schema(X_train, features_b),
        "examples": examples,
        "selection_frequency": freq.round(3).to_dict(),
        "shap_mean_abs": shap_rank.round(5).to_dict(),
    }
    joblib.dump({
        "pipeline": calibrated_b,
        "features": features_b,
        "model_name": best_b,
        "background": X_train[features_b].reset_index(drop=True),
        "metadata": meta,
    }, C.BEST_MODEL_PATH)
    joblib.dump({"pipeline": pipe_a, "features": list(C.ALL_FEATURES), "model_name": best_a,
                 "background": X_train.reset_index(drop=True)}, C.BEST_FULL_MODEL_PATH)
    C.MODEL_METADATA_PATH.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    write_report(meta, results, data_report, freq, perm, shap_rank)
    _log(f"Done in {time.time() - t_start:.1f}s")
    return meta


if __name__ == "__main__":
    main()
