"""Safe-inference behaviour: any input must give a sensible, explained answer."""
import joblib
import numpy as np
import pytest

from kidneycare import config as C
from kidneycare import inference as I

HEALTHY = dict(hemo=15.0, pcv=45.0, rbcc=5.3, sc=0.9, sg=1.02, al=0.0, htn="no", dm="no")
CKD = dict(hemo=8.5, pcv=26.0, rbcc=3.0, sc=4.0, sg=1.01, al=3.0, htn="yes", dm="yes")


@pytest.fixture(scope="module")
def deployed():
    if not C.BEST_MODEL_PATH.exists():
        pytest.skip("run the pipeline first")
    b = joblib.load(C.BEST_MODEL_PATH)
    full = joblib.load(C.BEST_FULL_MODEL_PATH)
    return b, I.training_ranges(full["background"])


def _p(deployed, values):
    b, rng = deployed
    return I.predict(b["pipeline"], b["features"], values, rng)


def test_clear_cases(deployed):
    assert _p(deployed, HEALTHY).probability < 0.05
    assert _p(deployed, CKD).probability > 0.95


@pytest.mark.parametrize("feature,value", [("hemo", 22), ("hemo", 25), ("pcv", 70), ("rbcc", 9)])
def test_high_healthy_values_do_not_flip_to_ckd(deployed, feature, value):
    """Without the range guard, the RBF SVM scored hemoglobin 25 as 91% CKD."""
    r = _p(deployed, {**HEALTHY, feature: value})
    assert r.probability < 0.1
    assert r.clipped


@pytest.mark.parametrize("feature", ["hemo", "pcv", "rbcc"])
def test_lower_blood_counts_never_lower_risk(deployed, feature):
    lo, hi = I.PLAUSIBLE_RANGES[feature]
    grid = np.linspace(lo, hi, 25)
    probs = [_p(deployed, {**HEALTHY, feature: v}).probability for v in grid]
    # risk at the low end must exceed risk at the high end
    assert probs[0] > 0.9 > probs[-1]


def test_impossible_values_are_rejected(deployed):
    r = _p(deployed, {**HEALTHY, "hemo": 30})
    assert r.probability is None and r.errors


def test_wrong_category_rejected(deployed):
    r = _p(deployed, {**HEALTHY, "htn": "maybe"})
    assert r.errors


def test_missing_data_marks_unreliable(deployed):
    b, _ = deployed
    r = _p(deployed, {f: np.nan for f in b["features"]})
    assert r.probability is not None and not r.reliable
    assert _p(deployed, HEALTHY).reliable


def test_clinical_flags(deployed):
    r = _p(deployed, {**HEALTHY, "sc": 5.0, "al": 2.0})
    labels = [lbl for lbl, _ in r.flags]
    assert C.label("sc") in labels and C.label("al") in labels
    assert not _p(deployed, HEALTHY).flags
