# 🩺 KidneyCare AI

**An Explainable Machine Learning System for Early Chronic Kidney Disease (CKD) Risk Screening**

*Turning Medical Data into Meaningful Insights with Explainable Machine Learning.*

Undergraduate Data Science semester project · Healthcare · Machine Learning

> ⚠️ **Disclaimer** — KidneyCare AI is an educational research project. Its predictions are **not** a
> medical diagnosis and must not be used for clinical decisions.

---

## What the project does

| Stage | What is done | Where |
|---|---|---|
| Data collection | Official UCI CKD dataset (400 records, 24 features) parsed from ARFF → CSV; malformed rows repaired | `src/kidneycare/data.py`, notebook 01 |
| Preprocessing | Type cleaning, inconsistent-category repair, impossible values → missing, duplicate check, target encoding; imputation + one-hot + scaling **inside the pipeline** | `data.py`, `pipeline.py`, notebook 02 |
| EDA | Statistical summary, class balance, Mann–Whitney & chi-square tests, effect sizes, correlation and multicollinearity analysis | notebook 03 |
| Visualisation | All 10 charts from the proposal + missing values, CV stability, calibration, SHAP | `viz.py`, notebooks 04 & 06, `reports/visualizations/` |
| Modelling | Logistic Regression, Decision Tree, Random Forest, SVM · stratified 80/20 split · stratified 5-fold CV | `pipeline.py`, `evaluate.py`, notebook 05 |
| **Unique contribution** | **Experiment A (all 24 features) vs Experiment B (top-8 raw features chosen *inside every CV fold*)** — accuracy, precision, recall, F1, ROC-AUC, training time, #features | `evaluate.py`, notebook 06 |
| Explainable AI | Permutation importance, model importance, SHAP (global beeswarm + per-patient explanations) | `explain.py`, notebook 06 |
| Application | Streamlit app: input form for the selected features, calibrated probability, SHAP explanation, model & data dashboards | `app/streamlit_app.py` |

### Methodological safeguards
- **No data leakage:** everything learned from data (imputation statistics, encoders, scalers, feature
  selection) is part of a scikit-learn `Pipeline`, so it is re-fitted on the training folds only.
  Rule-based cleaning (type fixes, fixed clinical validity ranges) does not use other records' statistics.
- **Model selection without the test set:** models are ranked by CV recall → CV F1 → CV ROC-AUC → stability.
  The hold-out test set (80 records) is used once, for the final report.
- **Recall first:** in screening, a missed CKD case (false negative) is the costliest error.
- **Calibrated confidence:** the deployed model is wrapped in Platt scaling (5-fold); Brier scores are reported.
- **Reproducible:** fixed random seed (42), one command regenerates every artifact.

---

## Quick start

Requires **Python 3.10–3.12** (3.12 tested).

```bash
cd KidneyCare-AI
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) Run the complete pipeline: data → figures → experiments → XAI → models → report (~1–2 min)
python scripts/run_pipeline.py

# 2) Launch the screening app
streamlit run app/streamlit_app.py

# 3) (optional) Re-generate and execute the notebooks
python scripts/build_notebooks.py --execute

# 4) Run the tests
pytest -q
```

To explore interactively, open `notebooks/` in Jupyter (`jupyter lab`) or VS Code and run them in order
01 → 06. They are stored with their outputs, so they can be read without being re-run.

---

## Project structure

```
KidneyCare-AI/
├── dataset/
│   ├── raw/chronic_kidney_disease_full.arff   # original UCI file (+ .info.txt)
│   ├── kidney_disease.csv                     # original data as CSV ('?' → empty)
│   ├── kidney_disease_cleaned.csv             # cleaned dataset
│   ├── processed_train.csv / processed_test.csv  # imputed, encoded, scaled (fit on train)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_data_visualization.ipynb
│   ├── 05_model_training.ipynb
│   └── 06_model_comparison.ipynb              # comparison + Explainable AI
├── src/kidneycare/                            # reusable, tested library code
│   ├── config.py        # paths, feature dictionary, constants
│   ├── data.py          # download, ARFF parsing, cleaning, split, outliers
│   ├── pipeline.py      # preprocessing, RawFeatureSelector, models
│   ├── evaluate.py      # experiments A/B, CV, test metrics, calibration
│   ├── explain.py       # permutation importance, SHAP
│   ├── viz.py           # all figures
│   └── train.py         # end-to-end orchestration
├── models/
│   ├── best_model.pkl          # deployed: calibrated, selected features (used by the app)
│   ├── best_model_full.pkl     # best model on all 24 features
│   └── model_metadata.json     # metrics, selected features, input ranges, examples
├── app/streamlit_app.py
├── reports/
│   ├── final_report.md         # auto-generated results report
│   ├── model_results.csv       # comparison table (CV mean/std + test metrics)
│   ├── cv_fold_scores.csv, feature_selection_frequency.csv,
│   ├── permutation_importance*.csv, shap_values_test.csv, outlier_summary.csv
│   └── visualizations/         # all PNG charts
├── presentation/
│   ├── KidneyIQ_Presentation.pptx        # 16-slide viva deck with speaker notes
│   └── build_deck.js                     # regenerates it (npm install, then node build_deck.js)
├── scripts/run_pipeline.py, scripts/build_notebooks.py
├── tests/                      # pytest suite
├── requirements.txt
└── README.md
```

---

## Dataset

**Chronic Kidney Disease** — UCI Machine Learning Repository
<https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease>

400 records · 24 input features (14 numeric, 10 categorical) · binary target (250 CKD / 150 not CKD) ·
missing values present. If `dataset/raw/` is empty, `scripts/run_pipeline.py` downloads it automatically.

| Code | Feature | Code | Feature |
|---|---|---|---|
| age | Age (years) | pcv | Packed cell volume (%) |
| bp | Diastolic blood pressure (mm/Hg) | wbcc | White blood cell count |
| sg | Urine specific gravity | rbcc | Red blood cell count |
| al / su | Urine albumin / sugar (grade 0–5) | htn | Hypertension |
| rbc / pc | Red blood cells / pus cells in urine | dm | Diabetes mellitus |
| pcc / ba | Pus cell clumps / bacteria | cad | Coronary artery disease |
| bgr | Random blood glucose (mg/dL) | appet | Appetite |
| bu | Blood urea (mg/dL) | pe | Pedal edema |
| sc | Serum creatinine (mg/dL) | ane | Anemia |
| sod / pot | Sodium / potassium (mEq/L) | hemo | Hemoglobin (g/dL) |

---

## Results

All numbers are produced by `scripts/run_pipeline.py` and written to `reports/final_report.md` and
`reports/model_results.csv`. See those files for the current values.

## Limitations

- Small (400 records), single-centre dataset; the classes are well separated, so near-perfect scores are
  common in the literature for this dataset and do **not** imply clinical readiness.
- No external validation cohort.
- Feature selection may swap between strongly correlated features (e.g. hemoglobin / packed cell volume).

## Tech stack

Python · Pandas · NumPy · Matplotlib · Seaborn · scikit-learn · SHAP · Streamlit · Jupyter · pytest
