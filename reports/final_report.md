# KidneyCare AI — Results Report

*Generated automatically on 2026-12-21 08:15 UTC by `scripts/run_pipeline.py`.*

> KidneyCare AI is an educational research project. Its predictions are NOT a medical diagnosis and must not be used for clinical decisions. Always consult a qualified healthcare professional.

## 1. Data

- Source: UCI Machine Learning Repository — Chronic Kidney Disease (https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease)
- Records: 400 · input features: 24 (14 numeric, 10 categorical)
- Class balance: 250 CKD / 150 Not CKD
- Missing cells: 1015 (10.6% of all values)
- Duplicates removed: 0
- Physiologically impossible values set to missing: {'sod': [4.5], 'pot': [39.0, 47.0]}
- Train / test split: 320 / 80 (stratified, seed 42)

Imputation (median / most frequent), one-hot encoding, scaling and feature selection are all fitted inside the scikit-learn pipeline, i.e. on training folds only.

## 2. Model comparison (5-fold stratified CV on the training set, mean ± SD)

| Experiment | Model | #Features | Accuracy | Precision | Recall | F1 | ROC-AUC | Train time (s) |
|---|---|---|---|---|---|---|---|---|
| A: All features | Logistic Regression | 24 | 0.991 ± 0.012 | 0.990 ± 0.019 | 0.995 ± 0.010 | 0.993 ± 0.010 | 0.999 ± 0.001 | 0.005 |
| A: All features | Decision Tree | 24 | 0.966 ± 0.023 | 0.971 ± 0.023 | 0.975 ± 0.027 | 0.973 ± 0.018 | 0.966 ± 0.026 | 0.005 |
| A: All features | Random Forest | 24 | 0.991 ± 0.012 | 0.986 ± 0.019 | 1.000 ± 0.000 | 0.993 ± 0.010 | 0.999 ± 0.001 | 0.123 |
| A: All features | SVM | 24 | 0.997 ± 0.006 | 0.995 ± 0.010 | 1.000 ± 0.000 | 0.998 ± 0.005 | 1.000 ± 0.000 | 0.010 |
| B: Selected features | Logistic Regression | 8 | 0.981 ± 0.018 | 0.981 ± 0.027 | 0.990 ± 0.020 | 0.985 ± 0.014 | 0.999 ± 0.002 | 0.152 |
| B: Selected features | Decision Tree | 8 | 0.972 ± 0.023 | 0.981 ± 0.028 | 0.975 ± 0.027 | 0.977 ± 0.018 | 0.979 ± 0.021 | 0.142 |
| B: Selected features | Random Forest | 8 | 0.991 ± 0.019 | 0.995 ± 0.010 | 0.990 ± 0.020 | 0.992 ± 0.015 | 1.000 ± 0.001 | 0.259 |
| B: Selected features | SVM | 8 | 0.984 ± 0.017 | 0.981 ± 0.027 | 0.995 ± 0.010 | 0.988 ± 0.013 | 0.999 ± 0.002 | 0.151 |

## 3. Hold-out test set (unseen during training and model selection)

| Experiment | Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | FN | FP |
|---|---|---|---|---|---|---|---|---|---|
| A: All features | Logistic Regression | 0.988 | 1.000 | 0.980 | 1.000 | 0.990 | 1.000 | 1 | 0 |
| A: All features | Decision Tree | 0.975 | 0.980 | 0.980 | 0.967 | 0.980 | 0.989 | 1 | 1 |
| A: All features | Random Forest | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 |
| A: All features | SVM | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 |
| B: Selected features | Logistic Regression | 0.988 | 0.980 | 1.000 | 0.967 | 0.990 | 1.000 | 0 | 1 |
| B: Selected features | Decision Tree | 0.963 | 1.000 | 0.940 | 1.000 | 0.969 | 0.989 | 3 | 0 |
| B: Selected features | Random Forest | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 |
| B: Selected features | SVM | 0.988 | 0.980 | 1.000 | 0.967 | 0.990 | 1.000 | 0 | 1 |

## 4. Selected models

Models are ranked by CV recall → CV F1 → CV ROC-AUC → lower F1 variance (the test set is never used for selection).

- **Best model, Experiment A (all 24 features):** SVM
- **Best model, Experiment B (8 features) — deployed in the app:** SVM
- Deployed input features: Hemoglobin (g/dL), Packed Cell Volume (%), Specific Gravity, Serum Creatinine (mg/dL), Red Blood Cell Count (millions/cmm), Hypertension, Albumin (urine) (grade 0–5), Diabetes Mellitus
- Probability calibration: Platt (sigmoid) scaling, internal 5-fold CV (built into the SVM pipeline); test Brier score 0.0074 (lower is better; 0 = perfect)

## 5. Full vs selected features — key finding

Using only **8 of 24 features (33%)**, the best Experiment B model reached CV recall 0.995 ± 0.010 and CV F1 0.988 ± 0.013, compared with CV recall 1.000 ± 0.000 and CV F1 0.998 ± 0.005 for the best model on all features.

Feature-selection stability across the 5 CV folds (fraction of folds in which the feature was among the top-k):

| Feature | Selected in folds |
|---|---|
| Specific Gravity | 100% |
| Albumin (urine) (grade 0–5) | 100% |
| Serum Creatinine (mg/dL) | 100% |
| Hemoglobin (g/dL) | 100% |
| Packed Cell Volume (%) | 100% |
| Hypertension | 100% |
| Red Blood Cell Count (millions/cmm) | 100% |
| Diabetes Mellitus | 80% |
| Sodium (mEq/L) | 20% |

## 6. Explainability

Permutation importance of the deployed model (test set, drop in F1):

| Feature | Importance |
|---|---|
| Specific Gravity | 0.0981 ± 0.0204 |
| Albumin (urine) (grade 0–5) | 0.0829 ± 0.0189 |
| Packed Cell Volume (%) | 0.0714 ± 0.0188 |
| Hemoglobin (g/dL) | 0.0609 ± 0.0167 |
| Diabetes Mellitus | 0.0312 ± 0.0118 |
| Red Blood Cell Count (millions/cmm) | 0.0249 ± 0.0115 |
| Hypertension | 0.0163 ± 0.0089 |
| Serum Creatinine (mg/dL) | 0.0119 ± 0.0091 |

Mean |SHAP| value on the test set (impact on predicted CKD probability):

| Feature | Mean abs SHAP |
|---|---|
| Specific Gravity | 0.0977 |
| Hemoglobin (g/dL) | 0.0852 |
| Packed Cell Volume (%) | 0.0796 |
| Albumin (urine) (grade 0–5) | 0.0763 |
| Diabetes Mellitus | 0.0436 |
| Hypertension | 0.0360 |
| Red Blood Cell Count (millions/cmm) | 0.0298 |
| Serum Creatinine (mg/dL) | 0.0242 |

## 7. Limitations

- 400 records from a single source (India, 2015); results may not generalise to other populations or hospitals. Near-perfect scores are typical for this dataset and partly reflect how clearly separated the two groups are in it; they are not evidence of clinical readiness.
- Missingness is substantial for some features (e.g. RBC, RBC count, WBC count, sodium, potassium) and may itself be informative.
- No external validation set; the hold-out test set has only 80 records, so each error changes metrics by ~1.2 points.

## 8. Figures

- `reports/visualizations/00_missing_values.png`
- `reports/visualizations/01_class_distribution.png`
- `reports/visualizations/02_age_histogram.png`
- `reports/visualizations/03_boxplot_creatinine_bp.png`
- `reports/visualizations/04_countplot_categorical.png`
- `reports/visualizations/05_correlation_heatmap.png`
- `reports/visualizations/06_scatter_indicators.png`
- `reports/visualizations/06b_key_markers_by_class.png`
- `reports/visualizations/07_feature_importance_permutation.png`
- `reports/visualizations/07b_feature_importance_full_model.png`
- `reports/visualizations/07c_feature_importance_random_forest.png`
- `reports/visualizations/08_confusion_matrix_deployed.png`
- `reports/visualizations/08_confusion_matrix_full.png`
- `reports/visualizations/09_roc_curves_A.png`
- `reports/visualizations/09_roc_curves_B.png`
- `reports/visualizations/10_model_comparison_A.png`
- `reports/visualizations/10_model_comparison_B.png`
- `reports/visualizations/10_model_comparison_test_A.png`
- `reports/visualizations/10_model_comparison_test_B.png`
- `reports/visualizations/11_experiment_A_vs_B.png`
- `reports/visualizations/12_cv_stability.png`
- `reports/visualizations/13_feature_selection_frequency.png`
- `reports/visualizations/14_shap_summary.png`
- `reports/visualizations/15_shap_single_patient.png`
- `reports/visualizations/16_calibration_curve.png`
