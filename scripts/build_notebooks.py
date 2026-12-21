"""Generate (and optionally execute) the six project notebooks.

    python scripts/build_notebooks.py            # write notebooks
    python scripts/build_notebooks.py --execute  # write + run them in place
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

SETUP = """\
import sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 160)

from kidneycare import config as C"""


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


HEADER = """\
# KidneyCare AI — {title}
**An Explainable Machine Learning System for Early CKD Risk Screening**

*Notebook {n} of 6* · {desc}

> ⚠️ Educational research project — not a medical diagnostic tool."""


def header(n, title, desc):
    return md(HEADER.format(n=n, title=title, desc=desc))


# --------------------------------------------------------------------------- #
NB1 = [
    header("01", "Data Exploration", "Load the original UCI dataset and understand its structure."),
    md("## 1. Setup"),
    code(SETUP),
    md("""## 2. Dataset collection
The data come from the **UCI Machine Learning Repository — Chronic Kidney Disease** dataset
(collected at Apollo Hospitals, India, 2015). The official archive contains an ARFF file, which
`kidneycare.data` parses into `dataset/kidney_disease.csv`. If the raw file is missing, it is
downloaded automatically from UCI.

The original ARFF file contains a few **malformed rows** (trailing commas and one doubled comma);
the parser removes those empty tokens so every record has exactly 25 fields."""),
    code("""from kidneycare.data import build_raw_csv, load_raw
build_raw_csv()
raw = load_raw()
print("Shape:", raw.shape)
raw.head()"""),
    md("## 3. Feature dictionary"),
    code("""info = pd.DataFrame([
    {"code": f, "feature": C.FEATURE_INFO[f]["label"], "unit": C.FEATURE_INFO[f]["unit"],
     "type": "numeric" if f in C.NUMERIC_FEATURES else "categorical"}
    for f in C.ALL_FEATURES])
info"""),
    md("## 4. Structure and data types\nEverything is read as text first so that we can inspect inconsistent entries before converting types."),
    code("""raw.info()"""),
    md("## 5. Missing values"),
    code("""missing = raw.drop(columns="id").isna().sum().to_frame("missing")
missing["percent"] = (missing["missing"] / len(raw) * 100).round(1)
print(f"Total missing cells: {missing['missing'].sum()} of {raw.drop(columns='id').size} "
      f"({missing['missing'].sum() / raw.drop(columns='id').size:.1%})")
missing.sort_values("missing", ascending=False)"""),
    md("## 6. Unique values in categorical columns\nWe look for typos, stray whitespace/tab characters and unexpected labels."),
    code("""for col in C.CATEGORICAL_FEATURES + ["class"]:
    print(f"{col:6s}", raw[col].value_counts(dropna=False).to_dict())"""),
    md("## 7. Numeric columns stored as text\nAny value that cannot be converted to a number indicates a data-entry problem."),
    code("""for col in C.NUMERIC_FEATURES:
    s = raw[col].dropna()
    bad = s[pd.to_numeric(s, errors="coerce").isna()]
    print(f"{col:5s} non-numeric entries: {bad.unique().tolist()}")"""),
    md("## 8. Target variable"),
    code("""raw["class"].value_counts()"""),
    code("""raw.duplicated(subset=[c for c in raw.columns if c != "id"]).sum()"""),
    md("""## 9. Summary of findings
* **400 records, 24 input features + 1 target** (14 numeric, 10 categorical).
* **Missing values are common** — several laboratory features (RBC, RBC count, WBC count, sodium, potassium)
  are missing for a substantial share of patients. Imputation must happen inside the model pipeline.
* The **target is imbalanced** (~62.5% CKD vs 37.5% Not CKD) → use stratified splitting and look at
  recall/F1/ROC-AUC, not accuracy alone.
* Ordinal urine tests (specific gravity, albumin, sugar) are coded as discrete grades.

Next: **02_data_preprocessing.ipynb**"""),
]

# --------------------------------------------------------------------------- #
NB2 = [
    header("02", "Data Preprocessing", "Clean the data and build a leakage-safe preprocessing pipeline."),
    code(SETUP),
    md("""## 1. Two kinds of preprocessing
| Step | Learned from data? | Where it happens |
|---|---|---|
| Strip whitespace/tabs, lower-case, `?` → missing | No | `clean_dataset()` — whole dataset |
| Convert numeric strings to numbers, validate category levels | No | `clean_dataset()` |
| Physiologically impossible values → missing (fixed clinical ranges) | No | `clean_dataset()` |
| Encode target (`ckd` → 1, `notckd` → 0), drop duplicates | No | `clean_dataset()` |
| Imputation (median / most frequent) | **Yes** | Pipeline — **training data only** |
| One-hot encoding, standard scaling | **Yes** | Pipeline — **training data only** |
| Feature selection | **Yes** | Pipeline — **inside every CV fold** |

Rule-based cleaning does not use statistics from other records, so it cannot leak test information.
Everything that *learns* from data is fitted on training data only."""),
    md("## 2. Rule-based cleaning"),
    code("""from kidneycare.data import load_raw, clean_dataset
report = {}
df = clean_dataset(load_raw(), report=report)
for k, v in report.items():
    print(f"{k:32s} {v}")"""),
    code("""df.dtypes.value_counts()"""),
    code("""df.head()"""),
    md("""**Implausible values.** Sodium of 4.5 mEq/L and potassium of 39–47 mEq/L are incompatible with life
and almost certainly data-entry errors (e.g. 4.7 typed as 47). They are set to missing using fixed
clinical ranges defined in `config.CLINICAL_VALID_RANGES`."""),
    md("## 3. Outlier analysis (IQR rule)\nOutliers are **analysed, not removed**: extreme creatinine, urea or glucose values are clinically real and are exactly what characterises advanced CKD."),
    code("""from kidneycare.data import outlier_summary
outlier_summary(df)"""),
    md("## 4. Stratified train / test split (80 / 20)"),
    code("""from kidneycare.data import train_test
X_train, X_test, y_train, y_test = train_test(df)
print("Train:", X_train.shape, " Test:", X_test.shape)
print("CKD share — train: %.3f  test: %.3f" % (y_train.mean(), y_test.mean()))"""),
    md("## 5. The preprocessing pipeline\nNumeric: median imputation → standard scaling. Categorical: most-frequent imputation → one-hot encoding (binary features become a single 0/1 column)."),
    code("""from kidneycare.pipeline import build_preprocessor
prep = build_preprocessor()
prep"""),
    code("""prep.fit(X_train)                     # fitted on TRAINING data only
Z_train = pd.DataFrame(prep.transform(X_train), columns=prep.get_feature_names_out(), index=X_train.index)
Z_test  = pd.DataFrame(prep.transform(X_test),  columns=prep.get_feature_names_out(), index=X_test.index)
print("Transformed shape:", Z_train.shape, "| missing after imputation:", int(Z_train.isna().sum().sum()))
Z_train.head()"""),
    code("""# Medians learned from the training set (used to fill missing numeric values)
num_imputer = prep.named_transformers_["num"].named_steps["impute"]
pd.Series(num_imputer.statistics_, index=prep.named_transformers_["num"].feature_names_in_).round(2)"""),
    md("## 6. Save cleaned and preprocessed datasets"),
    code("""df.to_csv(C.CLEAN_CSV, index=False)
Z_train.assign(**{C.TARGET: y_train}).to_csv(C.DATASET_DIR / "processed_train.csv")
Z_test.assign(**{C.TARGET: y_test}).to_csv(C.DATASET_DIR / "processed_test.csv")
print("Saved:", C.CLEAN_CSV.name, "processed_train.csv", "processed_test.csv")"""),
    md("""## 7. Summary
* Cleaned dataset: 400 records, correct types, consistent categories, binary target.
* No duplicate records were found.
* Imputation, encoding and scaling are wrapped in a scikit-learn `ColumnTransformer` and are re-fitted
  inside each training fold during cross-validation, preventing data leakage.

Next: **03_exploratory_data_analysis.ipynb**"""),
]

# --------------------------------------------------------------------------- #
NB3 = [
    header("03", "Exploratory Data Analysis", "Statistical analysis of clinical features and their relationship with CKD."),
    code(SETUP + """
from scipy import stats
from kidneycare.data import read_clean_csv
df = read_clean_csv()
df["Diagnosis"] = df[C.TARGET].map({0: "Not CKD", 1: "CKD"})"""),
    md("## 1. Statistical summary"),
    code("""df[C.NUMERIC_FEATURES].describe().T.round(2)"""),
    md("## 2. Class distribution"),
    code("""counts = df["Diagnosis"].value_counts()
pd.DataFrame({"records": counts, "percent": (counts / len(df) * 100).round(1)})"""),
    md("## 3. Numeric features by diagnosis\nMedians per class plus a **Mann–Whitney U test** (non-parametric; no normality assumption) and the effect size (rank-biserial correlation)."),
    code("""rows = []
for f in C.NUMERIC_FEATURES:
    a = df.loc[df[C.TARGET] == 1, f].dropna(); b = df.loc[df[C.TARGET] == 0, f].dropna()
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    rows.append({"feature": C.label(f), "median CKD": a.median(), "median Not CKD": b.median(),
                 "n CKD": len(a), "n Not CKD": len(b), "p-value": p,
                 "effect size (r_rb)": 1 - 2 * u / (len(a) * len(b))})
num_tests = pd.DataFrame(rows).sort_values("effect size (r_rb)", key=abs, ascending=False)
num_tests.style.format({"p-value": "{:.1e}", "effect size (r_rb)": "{:+.2f}",
                        "median CKD": "{:.2f}", "median Not CKD": "{:.2f}"})"""),
    md("## 4. Focus analyses requested in the proposal"),
    code("""focus = ["age", "bp", "sc", "hemo", "bgr", "al"]
df.groupby("Diagnosis")[focus].agg(["mean", "median", "std"]).T.round(2)"""),
    md("""**Interpretation**
* **Age** — CKD patients are older on average, but ages overlap heavily, so age alone is a weak signal.
* **Blood pressure** — higher in CKD, consistent with hypertension being both a cause and a consequence of CKD.
* **Serum creatinine** — the classic marker of reduced kidney filtration; markedly higher and highly skewed in CKD.
* **Hemoglobin** — lower in CKD (renal anaemia due to reduced erythropoietin production).
* **Blood glucose** — higher in CKD, reflecting diabetes as a leading cause of CKD.
* **Albumin** — in this dataset, *any* urinary albumin grade above 0 occurs almost exclusively in CKD records."""),
    code("""pd.crosstab(df["al"], df["Diagnosis"], margins=True)"""),
    md("## 5. Categorical features — chi-square tests of independence"),
    code("""rows = []
for f in C.CATEGORICAL_FEATURES:
    ct = pd.crosstab(df[f], df[C.TARGET])
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    rows.append({"feature": C.label(f), "chi2": chi2, "p-value": p,
                 "Cramér's V": np.sqrt(chi2 / (n * (min(ct.shape) - 1))),
                 "% CKD when abnormal/yes": 100 * ct.iloc[1, 1] / ct.iloc[1].sum()})
pd.DataFrame(rows).sort_values("Cramér's V", ascending=False).style.format(
    {"chi2": "{:.1f}", "p-value": "{:.1e}", "Cramér's V": "{:.2f}", "% CKD when abnormal/yes": "{:.0f}%"})"""),
    md("## 6. Correlation analysis"),
    code("""corr_target = df[C.NUMERIC_FEATURES + [C.TARGET]].corr()[C.TARGET].drop(C.TARGET)
corr_target.sort_values(key=abs, ascending=False).rename("Pearson r with CKD").round(3).to_frame()"""),
    code("""corr = df[C.NUMERIC_FEATURES].corr()
pairs = (corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
         .rename("r").reset_index().sort_values("r", key=abs, ascending=False))
pairs.head(8).round(3)"""),
    md("""**Multicollinearity.** Hemoglobin, packed cell volume and red-cell count are strongly correlated with
each other (they all measure red-cell mass), as are blood urea and serum creatinine (kidney filtration).
Tree models tolerate this; for Logistic Regression it can make individual coefficients unstable, and
it means feature-selection results may swap between correlated features."""),
    md("""## 7. Key EDA findings
1. The strongest single separators of CKD are **hemoglobin, packed cell volume, specific gravity,
   albumin, red-cell count, serum creatinine**, plus **hypertension** and **diabetes** history.
2. Many features show large effect sizes → the classes are well separated, so high model accuracy is
   expected. This is a property of this dataset, not proof of clinical performance.
3. Correlated feature groups suggest a **small feature subset** may preserve most of the predictive
   information — this motivates Experiment B.

Next: **04_data_visualization.ipynb**"""),
]

# --------------------------------------------------------------------------- #
NB4 = [
    header("04", "Data Visualization", "The EDA charts from the proposal (charts 1–6), saved to reports/visualizations/."),
    code(SETUP + """
from kidneycare import viz
from IPython.display import display
from kidneycare.data import read_clean_csv
df = read_clean_csv()
def show(fig, name):
    viz.save(fig, name); display(fig); plt.close(fig)"""),
    md("## 0. Missing values per feature"),
    code("""show(viz.plot_missing_values(df), "00_missing_values")"""),
    md("## 1. Bar chart — CKD vs Not CKD distribution"),
    code("""show(viz.plot_class_distribution(df), "01_class_distribution")"""),
    md("## 2. Histogram — patient age distribution"),
    code("""show(viz.plot_age_histogram(df), "02_age_histogram")"""),
    md("## 3. Box plots — serum creatinine and blood pressure\nCreatinine is shown on a log scale because CKD values span more than an order of magnitude."),
    code("""show(viz.plot_boxplots(df), "03_boxplot_creatinine_bp")"""),
    md("## 4. Count plots — categorical medical features"),
    code("""show(viz.plot_categorical_counts(df), "04_countplot_categorical")"""),
    md("## 5. Heatmap — correlation between numerical features"),
    code("""show(viz.plot_correlation_heatmap(df), "05_correlation_heatmap")"""),
    md("## 6. Scatter plots — relationships between selected medical indicators"),
    code("""show(viz.plot_scatter(df), "06_scatter_indicators")"""),
    md("## Extra — hemoglobin, glucose, albumin and specific gravity by diagnosis"),
    code("""show(viz.plot_feature_by_class(df), "06b_key_markers_by_class")"""),
    md("""## Observations
* CKD records dominate the dataset (≈ 5 : 3).
* Hemoglobin and packed cell volume form two clearly separated clusters — low values are almost always CKD.
* Serum creatinine and blood urea rise together in CKD patients (kidney filtration failure).
* Not-CKD records almost all have specific gravity ≥ 1.020 and albumin = 0.

Charts 7–10 (feature importance, confusion matrix, ROC curve, model comparison) are produced after model
training in notebooks 05 and 06.

Next: **05_model_training.ipynb**"""),
]

# --------------------------------------------------------------------------- #
NB5 = [
    header("05", "Model Training", "Train four algorithms in Experiment A (all features) and Experiment B (selected features)."),
    code(SETUP + """
from kidneycare.data import train_test
from kidneycare.pipeline import build_pipeline, get_models, RawFeatureSelector
from kidneycare.evaluate import run_experiments, rank_models, calibrate
from kidneycare.data import read_clean_csv
df = read_clean_csv()
X_train, X_test, y_train, y_test = train_test(df)
print("Train", X_train.shape, "Test", X_test.shape)"""),
    md("""## 1. Algorithms
| Model | Why it is included | Key settings |
|---|---|---|
| Logistic Regression | Interpretable linear baseline | L2, C = 1.0 |
| Decision Tree | Human-readable rules | max_depth = 5, min_samples_leaf = 3 (limits overfitting) |
| Random Forest | Robust ensemble of trees, handles interactions | 300 trees |
| Support Vector Machine | Strong margin-based classifier | RBF kernel, C = 1.0, probability outputs |"""),
    code("""get_models()"""),
    md("""## 2. Leakage-safe pipelines
Each model sits at the end of a pipeline. In **Experiment B**, a `RawFeatureSelector` is the first step: it
ranks the 24 *raw* clinical features with a Random Forest **fitted on the training fold only** (importance of
one-hot columns is summed back to their original feature) and keeps the top-k. Because it is part of the
pipeline, `cross_validate` re-runs selection in each fold, so validation data never influence which
features are chosen."""),
    code("""build_pipeline(get_models()["Random Forest"], select_k=C.N_SELECTED_FEATURES)"""),
    md("## 3. Run both experiments\nStratified 5-fold CV on the training set, then each pipeline is refit on the full training set and scored once on the held-out test set."),
    code("""results, folds, fitted = run_experiments(X_train, y_train, X_test, y_test)"""),
    code("""cols = ["experiment", "model", "n_features", "cv_accuracy_mean", "cv_precision_mean", "cv_recall_mean",
        "cv_f1_mean", "cv_f1_std", "cv_roc_auc_mean", "train_time_s"]
results[cols].round(4)"""),
    md("## 4. Which features does Experiment B select?\nWe refit the selector on each CV training fold to check how stable the selection is."),
    code("""from sklearn.model_selection import StratifiedKFold
skf = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
picks = []
for i, (tr, _) in enumerate(skf.split(X_train, y_train), 1):
    sel = RawFeatureSelector(k=C.N_SELECTED_FEATURES).fit(X_train.iloc[tr], y_train.iloc[tr])
    picks.append(pd.Series(1, index=sel.selected_features_, name=f"fold {i}"))
freq = pd.concat(picks, axis=1).fillna(0).astype(int)
freq["folds selected"] = freq.sum(axis=1)
freq.sort_values("folds selected", ascending=False).rename(index=C.label)"""),
    code("""final_sel = fitted[("B: Selected features", "Random Forest")].named_steps["select"]
final_sel.feature_scores_.rename(index=C.label).round(4).to_frame("importance (training set)")"""),
    md("## 5. Model selection\nRanking uses **cross-validated** scores only — recall first (a missed CKD case is the costliest error in screening), then F1, ROC-AUC and stability. The test set is kept for the final unbiased report."),
    code("""for exp in ["A: All features", "B: Selected features"]:
    display(rank_models(results, exp)[["model", "cv_recall_mean", "cv_f1_mean", "cv_roc_auc_mean", "cv_f1_std"]].round(4))"""),
    md("## 6. Probability calibration\nThe app shows a probability, so it must be meaningful (a displayed 80% should be right about 80% of the time). The SVM already produces probabilities through Platt scaling fitted with internal 5-fold CV; other models get Platt scaling added by `calibrate()`. Brier score (lower = better) on the test set:"),
    code("""from sklearn.metrics import brier_score_loss
for name in get_models():
    p = fitted[("B: Selected features", name)].predict_proba(X_test)[:, 1]
    print(f"{name:<20} Brier = {brier_score_loss(y_test, p):.4f}")
best_b = rank_models(results, "B: Selected features").iloc[0]["model"]
print("\\nDeployed model:", best_b)"""),
    md("""## 7. Produce all project artifacts
`kidneycare.train.main()` runs the exact same code path end-to-end (same seeds → same results) and writes:
`models/best_model.pkl` (deployed, calibrated, selected features), `models/best_model_full.pkl`,
`models/model_metadata.json`, `reports/model_results.csv`, every figure, and `reports/final_report.md`."""),
    code("""from kidneycare.train import main
meta = main()
print("Deployed:", meta["deployed_model"]["model"], "with", meta["deployed_model"]["features"])"""),
    md("Next: **06_model_comparison.ipynb**"),
]

# --------------------------------------------------------------------------- #
NB6 = [
    header("06", "Model Comparison & Explainable AI", "Compare models and experiments, then explain the deployed model."),
    code(SETUP + """
import json, joblib
from IPython.display import Image, display
from kidneycare import viz
from kidneycare.data import train_test
from kidneycare.explain import ShapExplainer
from kidneycare.data import read_clean_csv
df = read_clean_csv()
X_train, X_test, y_train, y_test = train_test(df)
results = pd.read_csv(C.RESULTS_CSV)
meta = json.loads(C.MODEL_METADATA_PATH.read_text())
def fig(name, width=820): display(Image(filename=str(C.FIG_DIR / f"{name}.png"), width=width))"""),
    md("## 1. Comparison table — cross-validation (mean ± SD)"),
    code("""tbl = results[["experiment", "model", "n_features"]].copy()
for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
    tbl[m] = results[f"cv_{m}_mean"].map("{:.3f}".format) + " ± " + results[f"cv_{m}_std"].map("{:.3f}".format)
tbl["train time (s)"] = results["train_time_s"].round(3)
tbl"""),
    md("## 2. Comparison table — hold-out test set"),
    code("""test_cols = ["experiment", "model", "test_accuracy", "test_precision", "test_recall", "test_specificity",
             "test_f1", "test_roc_auc", "test_brier", "test_fn", "test_fp"]
results[test_cols].round(3)"""),
    md("## 3. Chart 10 — model comparison"),
    code("""fig("10_model_comparison_A"); fig("10_model_comparison_B")"""),
    md("## 4. Chart 9 — ROC curves"),
    code("""fig("09_roc_curves_A", 520); fig("09_roc_curves_B", 520)"""),
    md("## 5. Chart 8 — confusion matrices"),
    code("""fig("08_confusion_matrix_full", 420); fig("08_confusion_matrix_deployed", 420)"""),
    md("## 6. Unique contribution — Full vs Selected features"),
    code("""fig("11_experiment_A_vs_B", 1000)"""),
    code("""summary = results.pivot_table(index="model", columns="experiment",
                              values=["cv_recall_mean", "cv_f1_mean", "cv_roc_auc_mean", "train_time_s", "n_features"])
summary.round(4)"""),
    code("""fig("12_cv_stability", 820); fig("13_feature_selection_frequency", 620)"""),
    md("## 7. Explainable AI — Chart 7: feature importance\nPermutation importance measures how much the test F1-score drops when a single feature is randomly shuffled — model-agnostic and computed on unseen data."),
    code("""pd.read_csv(C.REPORTS_DIR / "permutation_importance.csv").round(4)"""),
    code("""fig("07_feature_importance_permutation", 640); fig("07b_feature_importance_full_model", 640); fig("07c_feature_importance_random_forest", 640)"""),
    md("## 8. Explainable AI — SHAP\nSHAP values distribute each prediction among the input features (they sum to prediction − baseline). Each dot is one test patient; colour shows whether the feature value was low (blue) or high (red)."),
    code("""fig("14_shap_summary", 760)"""),
    md("### Explaining one individual prediction"),
    code("""bundle = joblib.load(C.BEST_MODEL_PATH)
pipe, feats = bundle["pipeline"], bundle["features"]
explainer = ShapExplainer(pipe, bundle["background"])
patient = X_test.loc[[y_test[y_test == 1].index[2]], feats]
proba = pipe.predict_proba(patient)[0, 1]
contrib = explainer.explain_one(patient)
print(f"Predicted probability of CKD: {proba:.3f}  (baseline {contrib.attrs['base_value']:.3f})")
display(contrib.round(4))
f = viz.plot_shap_waterfall(contrib, contrib.attrs["base_value"], proba); display(f); plt.close(f)"""),
    md("## 9. Calibration of the deployed model"),
    code("""fig("16_calibration_curve", 520)
print(meta["deployed_model"]["calibration"], "| test Brier score: %.4f" % meta["deployed_model"]["brier_calibrated"])"""),
    md("## 10. Conclusion"),
    code("""a, b = meta["best_full_model"], meta["deployed_model"]
print(f"Best model, all 24 features : {a['model']:<20} CV recall {a['metrics']['cv_recall_mean']:.3f}  "
      f"CV F1 {a['metrics']['cv_f1_mean']:.3f}  test recall {a['metrics']['test_recall']:.3f}")
print(f"Best model, {len(b['features'])} features     : {b['model']:<20} CV recall {b['metrics']['cv_recall_mean']:.3f}  "
      f"CV F1 {b['metrics']['cv_f1_mean']:.3f}  test recall {b['metrics']['test_recall']:.3f}")
print("Deployed features:", ", ".join(C.label(f) for f in b["features"]))"""),
    md("""**Findings**
* All four algorithms separate CKD from non-CKD records very well on this dataset; ensemble and
  margin-based models are the most consistent across folds.
* A small set of routine measurements (selected automatically inside cross-validation) retains
  practically the same recall and F1 as the full 24-feature models, with fewer inputs to collect.
* SHAP and permutation importance agree that **hemoglobin / packed cell volume, specific gravity,
  albumin and serum creatinine** dominate the predictions — clinically sensible markers of renal
  anaemia, urine concentration, proteinuria and filtration.

**Limitations.** 400 records from one hospital; near-perfect scores reflect a well-separated dataset
and are not evidence of clinical validity. External validation would be required before any real use.

The full auto-generated results are in `reports/final_report.md`; the interactive demo is
`streamlit run app/streamlit_app.py`."""),
]

NOTEBOOKS = {
    "01_data_exploration.ipynb": NB1,
    "02_data_preprocessing.ipynb": NB2,
    "03_exploratory_data_analysis.ipynb": NB3,
    "04_data_visualization.ipynb": NB4,
    "05_model_training.ipynb": NB5,
    "06_model_comparison.ipynb": NB6,
}


def build(execute: bool = False) -> None:
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb.cells = cells
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        path = NB_DIR / name
        if execute:
            from nbconvert.preprocessors import ExecutePreprocessor
            print("Executing", name, flush=True)
            ExecutePreprocessor(timeout=1200, kernel_name="python3").preprocess(
                nb, {"metadata": {"path": str(NB_DIR)}})
        nbf.write(nb, path)
        print("Wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    build(execute="--execute" in sys.argv)
