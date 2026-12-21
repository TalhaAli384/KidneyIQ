"""Data acquisition, parsing and cleaning for the UCI CKD dataset."""
from __future__ import annotations

import io
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C

ARFF_COLUMNS = [
    "age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba", "bgr", "bu", "sc",
    "sod", "pot", "hemo", "pcv", "wbcc", "rbcc", "htn", "dm", "cad", "appet",
    "pe", "ane", "class",
]


# --------------------------------------------------------------------------- #
# Acquisition
# --------------------------------------------------------------------------- #
def download_raw(dest_dir: Path = C.RAW_DIR) -> Path:
    """Download the official UCI archive and extract the full ARFF file.

    The UCI zip contains a RAR archive; it is extracted with ``bsdtar``
    (available by default on macOS and most Linux distributions).
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / "chronic_kidney_disease_full.arff"
    if target.exists():
        return target
    with urllib.request.urlopen(C.UCI_ZIP_URL, timeout=60) as resp:
        payload = resp.read()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        zipfile.ZipFile(io.BytesIO(payload)).extractall(tmp_path)
        for rar in tmp_path.glob("*.rar"):
            subprocess.run(["bsdtar", "-xf", str(rar), "-C", str(tmp_path)], check=True)
        found = next(tmp_path.rglob("chronic_kidney_disease_full.arff"))
        target.write_bytes(found.read_bytes())
    return target


def parse_arff(path: Path = C.RAW_ARFF) -> pd.DataFrame:
    """Parse the UCI ARFF file into a DataFrame of raw strings.

    The original file has a few malformed rows (trailing commas and one doubled
    comma). Empty tokens produced by those typos are removed so that every
    record has exactly 25 fields.
    """
    rows: list[list[str]] = []
    in_data = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        if stripped.lower() == "@data":
            in_data = True
            continue
        if not in_data:
            continue
        tokens = [t.strip() for t in stripped.split(",")]
        if len(tokens) > len(ARFF_COLUMNS):
            tokens = [t for t in tokens if t != ""]
        if len(tokens) != len(ARFF_COLUMNS):
            raise ValueError(f"Unparseable ARFF row ({len(tokens)} fields): {line!r}")
        rows.append(tokens)
    return pd.DataFrame(rows, columns=ARFF_COLUMNS)


def build_raw_csv(force: bool = False) -> Path:
    """Create ``dataset/kidney_disease.csv`` (original data, '?' -> empty)."""
    if C.RAW_CSV.exists() and not force:
        return C.RAW_CSV
    if not C.RAW_ARFF.exists():
        download_raw()
    df = parse_arff(C.RAW_ARFF).replace({"?": np.nan, "": np.nan})
    df.insert(0, "id", range(len(df)))
    df.to_csv(C.RAW_CSV, index=False)
    return C.RAW_CSV


def load_raw() -> pd.DataFrame:
    """Load the original dataset exactly as stored in ``kidney_disease.csv``."""
    build_raw_csv()
    return pd.read_csv(C.RAW_CSV, dtype=str, keep_default_na=True)


# --------------------------------------------------------------------------- #
# Cleaning (deterministic, row-wise rules only -> safe before the split)
# --------------------------------------------------------------------------- #
def clean_dataset(raw: pd.DataFrame, report: dict | None = None) -> pd.DataFrame:
    """Clean types and inconsistent values; drop duplicates.

    Nothing here is *learned* from the data (no means, medians or encoders), so
    it can be applied to the full dataset without leaking test information.
    Imputation, encoding and scaling live in the model pipeline instead.
    """
    report = report if report is not None else {}
    df = raw.copy()
    if "id" in df.columns:
        df = df.drop(columns="id")

    # 1. Normalise strings: strip whitespace/tabs, lower-case, '?' -> NaN
    for col in df.columns:
        s = df[col].astype("string").str.strip().str.replace("\t", "", regex=False)
        s = s.str.lower().replace({"?": pd.NA, "": pd.NA, "nan": pd.NA})
        df[col] = s

    # 2. Numeric columns -> float
    bad_numeric = {}
    for col in C.NUMERIC_FEATURES:
        converted = pd.to_numeric(df[col], errors="coerce")
        n_bad = int(converted.isna().sum() - df[col].isna().sum())
        if n_bad:
            bad_numeric[col] = n_bad
        df[col] = converted.astype(float)
    report["non_numeric_values_coerced"] = bad_numeric

    # 3. Categorical columns -> validated levels
    invalid_cat = {}
    for col in C.CATEGORICAL_FEATURES:
        allowed = set(C.CATEGORY_LEVELS[col])
        mask = df[col].notna() & ~df[col].isin(allowed)
        if mask.any():
            invalid_cat[col] = sorted(df.loc[mask, col].unique().tolist())
            df.loc[mask, col] = pd.NA
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    report["invalid_categories_removed"] = invalid_cat

    # 4. Physiologically impossible values -> NaN
    implausible = {}
    for col, (lo, hi) in C.CLINICAL_VALID_RANGES.items():
        mask = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
        if mask.any():
            implausible[col] = df.loc[mask, col].tolist()
            df.loc[mask, col] = np.nan
    report["implausible_values_set_missing"] = implausible

    # 5. Target encoding: ckd -> 1, notckd -> 0
    target = df[C.TARGET].astype(str).str.replace(r"\s+", "", regex=True)
    unknown = set(target.unique()) - {C.POSITIVE_LABEL, C.NEGATIVE_LABEL}
    if unknown:
        raise ValueError(f"Unexpected target labels: {unknown}")
    df[C.TARGET] = (target == C.POSITIVE_LABEL).astype(int)

    # 6. Duplicates
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    report["duplicates_removed"] = n_before - len(df)
    report["rows"] = len(df)
    report["missing_cells"] = int(df[C.ALL_FEATURES].isna().sum().sum())
    return df[C.ALL_FEATURES + [C.TARGET]]


def load_clean(save: bool = True) -> pd.DataFrame:
    """Load, clean and (optionally) persist ``kidney_disease_cleaned.csv``."""
    df = clean_dataset(load_raw())
    if save:
        df.to_csv(C.CLEAN_CSV, index=False)
    return df


def enforce_types(X: pd.DataFrame) -> pd.DataFrame:
    """Numeric features -> float, categorical -> object (works for pandas 2 and 3)."""
    X = X.copy()
    for col in X.columns:
        if col in C.NUMERIC_FEATURES:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
        elif col in C.CATEGORICAL_FEATURES:
            X[col] = X[col].astype(object).where(X[col].notna(), np.nan)
    return X


def read_clean_csv(path: Path = C.CLEAN_CSV) -> pd.DataFrame:
    """Read the cleaned CSV back with the correct feature types."""
    df = pd.read_csv(path)
    out = enforce_types(df[C.ALL_FEATURES])
    out[C.TARGET] = df[C.TARGET].astype(int)
    return out


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return enforce_types(df[C.ALL_FEATURES]), df[C.TARGET].astype(int).copy()


def train_test(df: pd.DataFrame):
    """Stratified hold-out split (80/20) with a fixed seed."""
    X, y = split_xy(df)
    return train_test_split(
        X, y, test_size=C.TEST_SIZE, stratify=y, random_state=C.RANDOM_STATE
    )


def outlier_summary(df: pd.DataFrame) -> pd.DataFrame:
    """IQR-based outlier counts for numeric features (analysis only)."""
    rows = []
    for col in C.NUMERIC_FEATURES:
        s = df[col].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s < lo) | (s > hi)).sum())
        rows.append({
            "feature": col, "label": C.label(col), "q1": q1, "q3": q3,
            "lower_fence": lo, "upper_fence": hi, "n_outliers": n_out,
            "pct_outliers": round(100 * n_out / len(s), 1) if len(s) else 0.0,
        })
    return pd.DataFrame(rows).sort_values("n_outliers", ascending=False)
