"""Safe inference for KidneyCare AI.

Wraps a trained pipeline so that *any* input a user types gives a meaningful answer:

1. **Validation** – values that are physiologically impossible are rejected with a clear message
   instead of being scored.
2. **Range guard** – RBF-kernel models (the deployed SVM) do not extrapolate: far outside the
   training data every kernel similarity tends to zero and the score drifts back towards the
   majority class (CKD). A hemoglobin of 25 g/dL scored as 91% CKD before this guard. Numeric
   inputs are therefore clipped to the range seen in training before scoring, and the clipping is
   reported. Clipping is monotone, so it never reverses the direction of an input's effect.
3. **Data sufficiency** – if too few of the model's inputs are known, the prediction would mostly
   reflect imputed (median) values, so it is marked as not reliable.
4. **Clinical reference check** – each value is compared with a typical adult reference range, so
   clearly abnormal results are shown even when the model's learned pattern does not react to them.

Nothing here changes the trained model or the reported evaluation results.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C

# Hard physiological limits: outside these a value is almost certainly a typing error.
PLAUSIBLE_RANGES: dict[str, tuple[float, float]] = {
    "age": (0, 120), "bp": (20, 200), "sg": (1.000, 1.040), "al": (0, 5), "su": (0, 5),
    "bgr": (20, 1500), "bu": (1, 500), "sc": (0.1, 80), "sod": (100, 200), "pot": (1.5, 15),
    "hemo": (2, 25), "pcv": (5, 75), "wbcc": (500, 60000), "rbcc": (0.5, 9),
}

# Typical adult reference ranges (educational guide; laboratories differ).
# (low, high, note-if-low, note-if-high)
REFERENCE_RANGES: dict[str, tuple[float | None, float | None, str, str]] = {
    "hemo": (12.0, 17.5, "low: anaemia is common in CKD", "above typical range"),
    "pcv": (36, 52, "low: consistent with anaemia", "above typical range"),
    "rbcc": (4.0, 6.1, "low: consistent with anaemia", "above typical range"),
    "sc": (0.5, 1.3, "below typical range", "high: reduced kidney filtration"),
    "bu": (15, 45, "below typical range", "high: urea retained by the kidneys"),
    "sg": (1.015, 1.030, "low: kidneys may not concentrate urine", "above typical range"),
    "al": (None, 0, "", "protein in urine (albuminuria): a key sign of kidney damage"),
    "su": (None, 0, "", "sugar in urine"),
    "bgr": (70, 140, "below typical range", "high blood glucose"),
    "sod": (135, 145, "low sodium", "high sodium"),
    "pot": (3.5, 5.0, "low potassium", "high potassium: can occur when kidneys fail"),
    "bp": (None, 90, "", "high diastolic blood pressure"),
    "wbcc": (4000, 11000, "below typical range", "above typical range"),
}
CATEGORICAL_FLAGS: dict[str, tuple[str, str]] = {
    "htn": ("yes", "hypertension: a major cause of CKD"),
    "dm": ("yes", "diabetes: the leading cause of CKD"),
    "cad": ("yes", "coronary artery disease"),
    "pe": ("yes", "pedal edema: fluid retention"),
    "ane": ("yes", "anaemia"),
    "appet": ("poor", "poor appetite"),
    "rbc": ("abnormal", "abnormal red cells in urine"),
    "pc": ("abnormal", "abnormal pus cells in urine"),
    "pcc": ("present", "pus cell clumps in urine"),
    "ba": ("present", "bacteria in urine"),
}

MIN_KNOWN_FRACTION = 0.5  # at least half of the model's inputs must be known


@dataclass
class Prediction:
    probability: float | None
    reliable: bool
    errors: list[str] = field(default_factory=list)
    clipped: list[str] = field(default_factory=list)
    imputed: list[str] = field(default_factory=list)
    flags: list[tuple[str, str]] = field(default_factory=list)  # (feature label, message)
    model_input: pd.DataFrame | None = None

    @property
    def is_ckd(self) -> bool:
        return self.probability is not None and self.probability >= 0.5


def training_ranges(background: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Min/max of each numeric column in the training data."""
    return {f: (float(background[f].min()), float(background[f].max()))
            for f in background.columns if f in C.NUMERIC_FEATURES}


def _fmt(v: float) -> str:
    return f"{v:g}"


def clinical_flags(values: dict) -> list[tuple[str, str]]:
    flags = []
    for f, v in values.items():
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        if f in REFERENCE_RANGES:
            lo, hi, low_note, high_note = REFERENCE_RANGES[f]
            if lo is not None and v < lo:
                flags.append((C.label(f), f"{_fmt(v)} is {low_note} (typical ≥ {_fmt(lo)})"))
            elif hi is not None and v > hi:
                typ = f"typical {_fmt(hi)}" if lo is None else f"typical {_fmt(lo)}–{_fmt(hi)}"
                flags.append((C.label(f), f"{_fmt(v)}: {high_note} ({typ})"))
        elif f in CATEGORICAL_FLAGS and v == CATEGORICAL_FLAGS[f][0]:
            flags.append((C.label(f), CATEGORICAL_FLAGS[f][1]))
    return flags


def predict(pipeline, features: list[str], values: dict,
            train_ranges: dict[str, tuple[float, float]]) -> Prediction:
    """Validate, guard and score one patient record. `values` maps feature -> value or NaN/None."""
    clean: dict = {}
    errors: list[str] = []
    for f in features:
        v = values.get(f, np.nan)
        if v is None or (isinstance(v, str) and v.strip().lower() in ("", "unknown")):
            v = np.nan
        if f in C.NUMERIC_FEATURES:
            try:
                v = float(v)
            except (TypeError, ValueError):
                errors.append(f"{C.label(f)}: '{v}' is not a number.")
                continue
            if not np.isnan(v) and f in PLAUSIBLE_RANGES:
                lo, hi = PLAUSIBLE_RANGES[f]
                if not lo <= v <= hi:
                    errors.append(f"{C.label(f)}: {_fmt(v)} is not a physiologically possible value "
                                  f"(expected {_fmt(lo)}–{_fmt(hi)}). Check the units.")
        else:
            if not (isinstance(v, float) and np.isnan(v)) and v not in C.CATEGORY_LEVELS[f]:
                errors.append(f"{C.label(f)}: '{v}' must be one of {', '.join(C.CATEGORY_LEVELS[f])}.")
        clean[f] = v

    if errors:
        return Prediction(None, False, errors=errors)

    imputed = [C.label(f) for f in features if isinstance(clean[f], float) and np.isnan(clean[f])]
    clipped = []
    scored = dict(clean)
    for f in features:
        if f in train_ranges and not np.isnan(scored[f]):
            lo, hi = train_ranges[f]
            if scored[f] < lo or scored[f] > hi:
                bound = lo if scored[f] < lo else hi
                clipped.append(f"{C.label(f)} {_fmt(scored[f])} → {_fmt(bound)}")
                scored[f] = bound

    x = pd.DataFrame([scored])[features]
    for f in features:
        x[f] = x[f].astype(float) if f in C.NUMERIC_FEATURES else x[f].astype(object)
    proba = float(pipeline.predict_proba(x)[0, 1])
    known = len(features) - len(imputed)
    return Prediction(
        probability=proba,
        reliable=known >= MIN_KNOWN_FRACTION * len(features),
        clipped=clipped,
        imputed=imputed,
        flags=clinical_flags(clean),
        model_input=x,
    )
