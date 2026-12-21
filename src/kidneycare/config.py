"""Project-wide configuration: paths, feature metadata and constants."""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT_DIR / "dataset"
RAW_DIR = DATASET_DIR / "raw"
RAW_ARFF = RAW_DIR / "chronic_kidney_disease_full.arff"
RAW_CSV = DATASET_DIR / "kidney_disease.csv"
CLEAN_CSV = DATASET_DIR / "kidney_disease_cleaned.csv"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIG_DIR = REPORTS_DIR / "visualizations"

BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"            # deployed (selected features)
BEST_FULL_MODEL_PATH = MODELS_DIR / "best_model_full.pkl"  # best model on all 24 features
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
RESULTS_CSV = REPORTS_DIR / "model_results.csv"
CV_FOLDS_CSV = REPORTS_DIR / "cv_fold_scores.csv"

UCI_URL = "https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/336/chronic+kidney+disease.zip"

# --------------------------------------------------------------------------- #
# Experiment constants
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
N_SELECTED_FEATURES = 8   # Experiment B feature budget

TARGET = "class"
POSITIVE_LABEL = "ckd"     # encoded as 1
NEGATIVE_LABEL = "notckd"  # encoded as 0
CLASS_NAMES = ["Not CKD", "CKD"]

# --------------------------------------------------------------------------- #
# Feature metadata (UCI attribute names)
# --------------------------------------------------------------------------- #
NUMERIC_FEATURES = [
    "age", "bp", "sg", "al", "su", "bgr", "bu", "sc",
    "sod", "pot", "hemo", "pcv", "wbcc", "rbcc",
]
CATEGORICAL_FEATURES = [
    "rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Ordinal-coded urine tests: treated as numeric (their order is meaningful).
ORDINAL_FEATURES = ["sg", "al", "su"]

CATEGORY_LEVELS = {
    "rbc": ["normal", "abnormal"],
    "pc": ["normal", "abnormal"],
    "pcc": ["notpresent", "present"],
    "ba": ["notpresent", "present"],
    "htn": ["no", "yes"],
    "dm": ["no", "yes"],
    "cad": ["no", "yes"],
    "appet": ["good", "poor"],
    "pe": ["no", "yes"],
    "ane": ["no", "yes"],
}

FEATURE_INFO: dict[str, dict] = {
    "age":   {"label": "Age", "unit": "years"},
    "bp":    {"label": "Blood Pressure (diastolic)", "unit": "mm/Hg"},
    "sg":    {"label": "Specific Gravity", "unit": "", "options": [1.005, 1.010, 1.015, 1.020, 1.025]},
    "al":    {"label": "Albumin (urine)", "unit": "grade 0–5", "options": [0, 1, 2, 3, 4, 5]},
    "su":    {"label": "Sugar (urine)", "unit": "grade 0–5", "options": [0, 1, 2, 3, 4, 5]},
    "rbc":   {"label": "Red Blood Cells (urine)", "unit": ""},
    "pc":    {"label": "Pus Cells", "unit": ""},
    "pcc":   {"label": "Pus Cell Clumps", "unit": ""},
    "ba":    {"label": "Bacteria", "unit": ""},
    "bgr":   {"label": "Blood Glucose (random)", "unit": "mg/dL"},
    "bu":    {"label": "Blood Urea", "unit": "mg/dL"},
    "sc":    {"label": "Serum Creatinine", "unit": "mg/dL"},
    "sod":   {"label": "Sodium", "unit": "mEq/L"},
    "pot":   {"label": "Potassium", "unit": "mEq/L"},
    "hemo":  {"label": "Hemoglobin", "unit": "g/dL"},
    "pcv":   {"label": "Packed Cell Volume", "unit": "%"},
    "wbcc":  {"label": "White Blood Cell Count", "unit": "cells/cumm"},
    "rbcc":  {"label": "Red Blood Cell Count", "unit": "millions/cmm"},
    "htn":   {"label": "Hypertension", "unit": ""},
    "dm":    {"label": "Diabetes Mellitus", "unit": ""},
    "cad":   {"label": "Coronary Artery Disease", "unit": ""},
    "appet": {"label": "Appetite", "unit": ""},
    "pe":    {"label": "Pedal Edema", "unit": ""},
    "ane":   {"label": "Anemia", "unit": ""},
}

# Physiologically impossible values -> treated as missing (fixed domain rules,
# not learned from data, so applying them before the split causes no leakage).
CLINICAL_VALID_RANGES = {
    "sod": (100.0, 200.0),   # two records have sodium 4.5 (likely entry error)
    "pot": (1.5, 15.0),      # two records have potassium 39 / 47 (likely 3.9 / 4.7)
}

DISCLAIMER = (
    "KidneyCare AI is an educational research project. Its predictions are NOT a "
    "medical diagnosis and must not be used for clinical decisions. Always consult "
    "a qualified healthcare professional."
)


def label(feature: str) -> str:
    """Human-readable label for a feature, with unit when available."""
    info = FEATURE_INFO.get(feature, {})
    name = info.get("label", feature)
    unit = info.get("unit")
    return f"{name} ({unit})" if unit else name
