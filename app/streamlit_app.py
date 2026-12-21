"""KidneyIQ — explainable CKD risk screening (educational use only).

Run from the project root:   streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import html
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kidneycare import config as C  # noqa: E402
from kidneycare.data import read_clean_csv, train_test  # noqa: E402
from kidneycare import inference as I  # noqa: E402
from kidneycare.explain import ShapExplainer  # noqa: E402

APP_NAME = "KidneyIQ"
DISCLAIMER = C.DISCLAIMER.replace("KidneyCare AI", APP_NAME)
NAVY, BLUE, ORANGE, MUTED = "#22344F", "#257de0", "#f47230", "#6A7B92"

st.set_page_config(
    page_title="KidneyIQ · CKD Risk Screening",
    page_icon=str(ROOT / "app" / "assets" / "logo.png"),
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
st.markdown(
    f"""
<style>
  [data-testid="stDecoration"], [data-testid="stToolbar"], footer {{display: none !important;}}
  header[data-testid="stHeader"] {{background: transparent; height: 0;}}
  .block-container {{padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1240px;}}
  h1, h2, h3, h4 {{letter-spacing: -0.01em; color: {NAVY};}}

  .kc-hero {{background: {NAVY}; color: #fff; border-radius: 16px; padding: 1.5rem 1.8rem;
             display: flex; align-items: center; justify-content: space-between; gap: 1.5rem; flex-wrap: wrap;}}
  .kc-hero-left {{display: flex; align-items: center; gap: 1.1rem;}}
  .kc-logo-wrap {{perspective: 400px; flex-shrink: 0;}}
  .kc-logo {{width: 76px; height: 76px; transform-style: preserve-3d;
             animation: kc-tilt 7s ease-in-out infinite;
             filter: drop-shadow(0 10px 14px rgba(0,0,0,0.35));}}
  .kc-logo svg {{width: 100%; height: 100%; display: block;}}
  @keyframes kc-tilt {{
    0%, 100% {{transform: rotateY(-16deg) rotateX(8deg) translateY(0);}}
    50%      {{transform: rotateY(16deg) rotateX(-4deg) translateY(-4px);}}
  }}
  @media (prefers-reduced-motion: reduce) {{ .kc-logo {{animation: none; transform: rotateY(-10deg) rotateX(6deg);}} }}
  .kc-hero h1 .iq {{color: #FF9A62;}}
  .kc-hero h1 {{color: #fff; font-size: 1.85rem; margin: 0; padding: 0; line-height: 1.15;}}
  .kc-hero p {{color: #C9D3E1; margin: 0.25rem 0 0 0; font-size: 1rem;}}
  .kc-chips {{display: flex; flex-wrap: wrap; gap: 0.45rem;}}
  .kc-chip {{background: rgba(255,255,255,0.10); border: 1px solid rgba(255,255,255,0.18);
             color: #fff; padding: 0.28rem 0.7rem; border-radius: 999px; font-size: 0.82rem; white-space: nowrap;}}
  .kc-chip b {{color: #FFC7A8; font-weight: 600;}}

  .kc-notice {{background: #FFF8F3; border: 1px solid #F8D9C6; color: #5B3A26; border-radius: 10px;
               padding: 0.6rem 0.95rem; font-size: 0.88rem; margin: 0.9rem 0 0.4rem 0;}}

  .kc-section {{font-size: 0.76rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
                color: {MUTED}; margin: 0.3rem 0 0.1rem 0;}}
  .kc-ref {{font-size: 0.78rem; color: {MUTED}; margin: -0.6rem 0 0.5rem 0;}}

  .kc-result {{border-radius: 14px; padding: 1.2rem 1.35rem; margin-bottom: 0.9rem;}}
  .kc-result .lbl {{font-size: 0.76rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.8;}}
  .kc-result .verdict {{font-size: 1.6rem; font-weight: 700; margin: 0.25rem 0 0.15rem 0; line-height: 1.2;}}
  .kc-result .prob {{font-size: 2.6rem; font-weight: 700; line-height: 1.05;}}
  .kc-result .sub {{font-size: 0.86rem; opacity: 0.85;}}
  .kc-ckd {{background: #FFF4EE; border: 1px solid #F8CDB5; color: #7A3412;}}
  .kc-ok {{background: #F1F7FF; border: 1px solid #C5DCF8; color: #123E73;}}
  .kc-na {{background: #F4F6F9; border: 1px solid #D5DCE5; color: #334155;}}
  .kc-bar {{position: relative; height: 10px; background: #E2E8F0; border-radius: 6px; margin: 0.9rem 0 0.3rem 0;}}
  .kc-bar .fill {{height: 10px; border-radius: 6px;}}
  .kc-bar .tick {{position: absolute; left: 50%; top: -4px; width: 2px; height: 18px; background: {NAVY};}}
  .kc-scale {{display: flex; justify-content: space-between; font-size: 0.75rem; opacity: 0.75;}}
  .kc-band {{display: inline-block; padding: 0.15rem 0.6rem; border-radius: 999px; font-size: 0.78rem;
             font-weight: 600; margin-top: 0.7rem;}}

  .kc-empty {{border: 1.5px dashed #CBD5E1; border-radius: 14px; padding: 2.4rem 1.4rem; text-align: center;
              color: {MUTED};}}
  .kc-empty b {{color: {NAVY}; display: block; font-size: 1.05rem; margin-bottom: 0.3rem;}}

  .kc-footer {{margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid #E5E9F0; color: {MUTED};
               font-size: 0.8rem; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem;}}
  div[data-testid="stMetric"] {{background: #F7F9FC; border: 1px solid #E5E9F0; border-radius: 12px;
                                padding: 0.8rem 1rem;}}
  div[data-testid="stMetricLabel"] p {{font-size: 0.8rem; color: {MUTED};}}
</style>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Data & model loading
# --------------------------------------------------------------------------- #
FEATURE_GROUPS = {
    "Blood tests": ["hemo", "pcv", "rbcc", "sc", "bu", "bgr", "sod", "pot", "wbcc"],
    "Urine tests": ["sg", "al", "su", "rbc", "pc", "pcc", "ba"],
    "Vitals": ["age", "bp"],
    "Medical history": ["htn", "dm", "cad", "appet", "pe", "ane"],
}


@st.cache_resource(show_spinner="Loading model…")
def load_bundle():
    return joblib.load(C.BEST_MODEL_PATH) if C.BEST_MODEL_PATH.exists() else None


@st.cache_resource(show_spinner="Loading full-panel model…")
def load_full_bundle():
    return joblib.load(C.BEST_FULL_MODEL_PATH) if C.BEST_FULL_MODEL_PATH.exists() else None


@st.cache_resource(show_spinner="Preparing explainer…")
def load_explainer(mode: str):
    b = load_bundle() if mode == "quick" else load_full_bundle()
    return ShapExplainer(b["pipeline"], b["background"], max_background=60)


@st.cache_data
def training_data():
    """The 320-record training split: source of ranges, medians and defaults."""
    df = load_clean()
    X_tr, X_te, y_tr, y_te = train_test(df)
    return X_tr, X_te, y_tr, y_te


@st.cache_data
def build_schema() -> dict:
    X_tr = training_data()[0]
    out = {}
    for f in C.ALL_FEATURES:
        col = X_tr[f]
        if f in C.CATEGORICAL_FEATURES:
            out[f] = {"kind": "categorical", "levels": C.CATEGORY_LEVELS[f], "default": col.mode().iloc[0]}
        elif f in ("sg", "al", "su"):
            out[f] = {"kind": "ordinal", "options": sorted(col.dropna().unique().tolist()),
                      "default": float(col.median())}
        else:
            big = col.max() >= 100 or f in ("age", "bp")
            out[f] = {"kind": "numeric", "min": float(col.min()), "max": float(col.max()),
                      "default": float(col.median()), "step": 1.0 if big else 0.1,
                      "fmt": "%.0f" if big else "%.1f"}
    return out


@st.cache_data
def test_examples() -> dict:
    """The most complete CKD and Not CKD records from the held-out TEST set."""
    _, X_te, _, y_te = training_data()
    out = {}
    for name, cls in (("CKD", 1), ("Not CKD", 0)):
        sub = X_te[y_te == cls]
        best = sub.loc[sub.isna().sum(axis=1).sort_values(kind="stable").index[0]]
        out[name] = {f: (None if pd.isna(v) else v) for f, v in best.items()}
    return out


@st.cache_data
def load_results():
    return pd.read_csv(C.RESULTS_CSV) if C.RESULTS_CSV.exists() else None


@st.cache_data
def load_clean():
    return read_clean_csv() if C.CLEAN_CSV.exists() else None


@st.cache_data
def class_medians() -> dict:
    """Per-class medians from the TRAINING split only (shown as reference values)."""
    X_tr, _, y_tr, _ = training_data()
    return {f: (float(X_tr.loc[y_tr == 0, f].median()), float(X_tr.loc[y_tr == 1, f].median()))
            for f in C.NUMERIC_FEATURES}


bundle = load_bundle()
if bundle is None:
    st.error("No trained model found. Run `python scripts/run_pipeline.py` from the project root first.")
    st.stop()

pipe = bundle["pipeline"]
features: list[str] = bundle["features"]
meta: dict = bundle["metadata"]
schema: dict = meta["input_schema"]
dm = meta["deployed_model"]
m = dm["metrics"]
medians = class_medians()
full_bundle = load_full_bundle()
full_schema = build_schema()
train_ranges = I.training_ranges(training_data()[0])


def pct(p: float) -> str:
    return ">99.9%" if p > 0.999 else ("<0.1%" if p < 0.001 else f"{p:.1%}")


def fmt_num(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:g}"


def figure(name: str, caption: str | None = None) -> None:
    path = C.FIG_DIR / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
LOGO = " ".join((ROOT / "app" / "assets" / "logo.svg").read_text().split())
st.markdown(
    f"""
<div class="kc-hero">
  <div class="kc-hero-left">
    <div class="kc-logo-wrap"><div class="kc-logo">{LOGO}</div></div>
    <div>
      <h1>Kidney<span class="iq">IQ</span></h1>
      <p>Explainable machine learning for early Chronic Kidney Disease risk screening</p>
    </div>
  </div>
  <div class="kc-chips">
    <span class="kc-chip">Model <b>{dm['model']}</b></span>
    <span class="kc-chip">Inputs <b>{len(features)} of 24</b></span>
    <span class="kc-chip">CV recall <b>{m['cv_recall_mean']:.3f}</b></span>
    <span class="kc-chip">Test ROC-AUC <b>{m['test_roc_auc']:.3f}</b></span>
  </div>
</div>
<div class="kc-notice"><b>Educational research tool.</b> Results describe statistical patterns in a public
research dataset. They are not a medical diagnosis and must not be used for clinical decisions.</div>
""",
    unsafe_allow_html=True,
)

tab_pred, tab_perf, tab_data, tab_about = st.tabs([
    ":material/stethoscope: Risk screening",
    ":material/insights: Model performance",
    ":material/dataset: Dataset insights",
    ":material/info: About",
])

# --------------------------------------------------------------------------- #
# Risk screening
# --------------------------------------------------------------------------- #
MODES = {
    "Quick screening · 8 key tests": "quick",
    "Full panel · all 24 features": "full",
}

with tab_pred:
    st.subheader("Patient measurements")
    mode_label = st.segmented_control(
        "Screening mode", list(MODES), default=list(MODES)[0], key="mode_choice",
        help="Quick screening uses the deployed model (8 features, Experiment B). The full panel uses "
             "the best all-features model (Experiment A) and accepts every test in the dataset.",
    ) or list(MODES)[0]
    mode = MODES[mode_label]
    active = bundle if mode == "quick" else full_bundle
    if active is None:
        st.error("The full-panel model was not found. Run `python scripts/run_pipeline.py` first.")
        st.stop()
    a_feats: list[str] = active["features"]

    left, right = st.columns([7, 5], gap="large")
    with left:
        preset_choice = st.segmented_control(
            "Start from", ["Blank form", "CKD example", "Not CKD example"],
            default="Blank form", key=f"preset_{mode}",
            help="Examples are real records from the held-out test set, which the model never saw in training.",
        ) or "Blank form"
        if preset_choice == "CKD example":
            preset = test_examples()["CKD"]
        elif preset_choice == "Not CKD example":
            preset = test_examples()["Not CKD"]
        else:
            preset = {f: None for f in a_feats}
        form_key = f"{mode}_{preset_choice.replace(' ', '_')}"
        st.caption(
            f"Enter any values you have for these {len(a_feats)} features. Leave a field blank or choose "
            "*Unknown* if it was not measured. Impossible values are rejected, values beyond the training "
            "data are capped to its range, and every value is checked against typical adult reference ranges.")

        n_cols = 2 if mode == "quick" else 3
        with st.form(f"patient_form_{mode}", border=True):
            values: dict = {}
            for group, fs in FEATURE_GROUPS.items():
                fs = [f for f in fs if f in a_feats]
                if not fs:
                    continue
                st.markdown(f"<div class='kc-section'>{group}</div>", unsafe_allow_html=True)
                cols = st.columns(n_cols)
                for i, f in enumerate(fs):
                    s = full_schema[f]
                    d = preset.get(f, s["default"]) if f in preset else s["default"]
                    with cols[i % n_cols]:
                        if s["kind"] == "categorical":
                            opts = ["Unknown"] + s["levels"]
                            d = d if d in opts else "Unknown"
                            v = st.selectbox(C.label(f), opts, index=opts.index(d), key=f"{f}_{form_key}")
                            values[f] = np.nan if v == "Unknown" else v
                        elif s["kind"] == "ordinal":
                            opts = ["Unknown"] + [f"{o:g}" for o in s["options"]]
                            d_str = "Unknown" if d is None or pd.isna(d) else \
                                f"{min(s['options'], key=lambda o: abs(o - float(d))):g}"
                            v = st.selectbox(C.label(f), opts, index=opts.index(d_str), key=f"{f}_{form_key}")
                            values[f] = np.nan if v == "Unknown" else float(v)
                        else:
                            lo, hi = I.PLAUSIBLE_RANGES[f]
                            v = st.number_input(
                                C.label(f), min_value=float(lo), max_value=float(hi),
                                value=None if d is None or pd.isna(d) else float(min(max(d, lo), hi)),
                                step=s["step"], format=s["fmt"], placeholder="Unknown",
                                key=f"{f}_{form_key}",
                                help=f"Accepted: {fmt_num(lo)}–{fmt_num(hi)}. "
                                     f"Seen in training: {fmt_num(s['min'])}–{fmt_num(s['max'])}.",
                            )
                            values[f] = np.nan if v is None else v
                        if f in medians:
                            ok, ckd = medians[f]
                            st.markdown(f"<div class='kc-ref'>Median: Not CKD {fmt_num(ok)} · "
                                        f"CKD {fmt_num(ckd)}</div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("Run screening", type="primary", width="stretch",
                                              icon=":material/play_arrow:")

    if submitted:
        with st.spinner("Scoring and explaining…"):
            pred = I.predict(active["pipeline"], a_feats, values, train_ranges)
            contrib = None
            if pred.probability is not None:
                contrib = load_explainer(mode).explain_one(pred.model_input)
                # show the values the user typed, not the capped ones
                contrib["value"] = [values.get(f, np.nan) for f in contrib["feature"]]
        st.session_state["result"] = {"mode": mode, "pred": pred, "contrib": contrib, "values": values,
                                      "time": datetime.now().strftime("%Y-%m-%d %H:%M")}

    with right:
        st.subheader("Screening result")
        res = st.session_state.get("result")
        if res is not None and res["mode"] != mode:
            res = None
        if res is None:
            st.markdown("<div class='kc-empty'><b>No result yet</b>Enter the values you have (at least half "
                        "of the fields), or start from an example, then select <i>Run screening</i>."
                        "</div>", unsafe_allow_html=True)
        elif res["pred"].errors:
            st.error("**Please check these values.** Nothing was scored.\n\n" +
                     "\n".join(f"- {e}" for e in res["pred"].errors), icon=":material/error:")
        else:
            pred, contrib = res["pred"], res["contrib"]
            proba, is_ckd = pred.probability, pred.is_ckd
            color = ORANGE if is_ckd else BLUE
            if not pred.reliable:
                band, band_bg, band_fg = "Not enough data: result not reliable", "#E2E8F0", "#334155"
            elif proba >= 0.8:
                band, band_bg, band_fg = "High estimated risk", "#FBD9C6", "#7A3412"
            elif proba > 0.2:
                band, band_bg, band_fg = "Uncertain: review carefully", "#FFEFC2", "#6B4E00"
            else:
                band, band_bg, band_fg = "Low estimated risk", "#D3E6FC", "#123E73"
            if pred.reliable:
                verdict = "CKD pattern detected" if is_ckd else "No CKD pattern detected"
                card_cls = "kc-ckd" if is_ckd else "kc-ok"
            else:
                verdict, card_cls, color = "Not enough information", "kc-na", "#94A3B8"
            known = len(a_feats) - len(pred.imputed)
            st.markdown(
                f"""
<div class="kc-result {card_cls}">
  <div class="lbl">Model output · {known} of {len(a_feats)} inputs known</div>
  <div class="verdict">{verdict}</div>
  <div class="prob">{html.escape(pct(proba))}</div>
  <div class="sub">estimated probability of CKD (calibrated)</div>
  <div class="kc-bar"><div class="fill" style="width:{proba * 100:.1f}%;background:{color}"></div><div class="tick"></div></div>
  <div class="kc-scale"><span>0%</span><span>threshold 50%</span><span>100%</span></div>
  <span class="kc-band" style="background:{band_bg};color:{band_fg}">{band}</span>
</div>""",
                unsafe_allow_html=True,
            )
            if not pred.reliable:
                st.warning(f"Only {known} of {len(a_feats)} inputs were given, so this estimate mostly reflects "
                           "typical (median) values. Enter at least half of the fields for a meaningful result.",
                           icon=":material/warning:")
            if pred.clipped:
                st.info("Beyond the range of the training data, so capped to it before scoring: " +
                        "; ".join(pred.clipped) + ".", icon=":material/straighten:")
            if pred.imputed and pred.reliable:
                st.caption(f"Unknown, filled with training medians: {', '.join(pred.imputed)}.")

            with st.container(border=True):
                st.markdown("**Clinical reference check**")
                if pred.flags:
                    for lbl, msg in pred.flags:
                        st.markdown(f":orange[:material/error:] **{lbl}**: {msg}")
                    if pred.reliable and not is_ckd and len(pred.flags) >= 2:
                        st.caption("Some values are outside typical ranges even though the model does not "
                                   "match the overall CKD pattern. Abnormal results deserve medical review.")
                else:
                    st.markdown(":blue[:material/check_circle:] All entered values are within typical "
                                "adult reference ranges.")
                st.caption("Typical adult ranges for guidance only; laboratories differ.")

            with st.container(border=True):
                st.markdown("**What drove this result**")
                chart = contrib.head(10).copy()
                chart["Direction"] = np.where(chart["contribution"] > 0, "Raises risk", "Lowers risk")
                chart["Feature"] = [
                    f"{C.FEATURE_INFO[f]['label']} = "
                    f"{'unknown' if pd.isna(v) else (f'{v:g}' if isinstance(v, float) else v)}"
                    for f, v in zip(chart["feature"], chart["value"])]
                spec = {
                    "height": 28 * len(chart) + 10, "width": "container",
                    "autosize": {"type": "fit-x", "contains": "padding"},
                    "mark": {"type": "bar", "cornerRadiusEnd": 3, "height": {"band": 0.68}},
                    "encoding": {
                        "y": {"field": "Feature", "type": "nominal", "sort": None, "title": None,
                              "axis": {"labelLimit": 210, "labelOverlap": False, "labelFontSize": 12,
                                       "ticks": False, "grid": False}},
                        "x": {"field": "contribution", "type": "quantitative",
                              "title": "Change in CKD probability",
                              "axis": {"format": "+.2f", "tickCount": 5}},
                        "color": {"field": "Direction", "type": "nominal",
                                  "scale": {"domain": ["Raises risk", "Lowers risk"], "range": [ORANGE, BLUE]},
                                  "legend": {"orient": "top", "direction": "horizontal", "title": None}},
                        "tooltip": [{"field": "Feature"},
                                    {"field": "contribution", "format": "+.3f", "title": "Contribution"}],
                    },
                }
                st.vega_lite_chart(chart[["Feature", "contribution", "Direction"]], spec, width="stretch")
                st.caption(f"SHAP contributions relative to the average prediction "
                           f"({contrib.attrs['base_value']:.2f})"
                           + (". Top 10 of 24 shown." if len(contrib) > 10 else "."))

            vals = res["values"]
            summary = "\n".join([
                "# KidneyIQ: screening summary",
                f"Generated: {res['time']}",
                f"Mode: {mode_label}",
                "",
                f"Result: {verdict}",
                f"Estimated probability of CKD: {pct(proba)} ({band})",
                "",
                "## Inputs",
                *[f"- {C.label(f)}: {'unknown' if pd.isna(vals[f]) else vals[f]}" for f in a_feats],
                "",
                "## Clinical reference check",
                *([f"- {l}: {msg}" for l, msg in pred.flags] or ["- All values within typical ranges"]),
                "",
                "## Main contributing factors",
                *[f"- {r.label}: {r.contribution:+.3f}" for r in contrib.head(3).itertuples()],
                "",
                DISCLAIMER,
            ])
            st.download_button("Download summary", summary, file_name="kidneycare_screening_summary.md",
                               mime="text/markdown", icon=":material/download:", width="stretch")

# --------------------------------------------------------------------------- #
# Model performance
# --------------------------------------------------------------------------- #
with tab_perf:
    results = load_results()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Deployed model", f"{dm['model']} · {len(features)} inputs")
    k2.metric("Cross-validated recall", f"{m['cv_recall_mean']:.3f}",
              help="Mean of stratified 5-fold CV on 320 training records")
    k3.metric("Test-set recall", f"{m['test_recall']:.3f}",
              help=f"{int(m['test_tp'])} of {int(m['test_tp'] + m['test_fn'])} CKD cases found")
    k4.metric("Test-set ROC-AUC", f"{m['test_roc_auc']:.3f}",
              help=f"Brier score {dm['brier_calibrated']:.4f}")

    if results is not None:
        st.markdown("#### Model comparison")
        view = st.segmented_control("Evaluation", ["Cross-validation", "Hold-out test set"],
                                    default="Cross-validation", key="perf_view",
                                    label_visibility="collapsed") or "Cross-validation"
        metrics = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
                   "f1": "F1-score", "roc_auc": "ROC-AUC"}
        tbl = pd.DataFrame({
            "Experiment": results["experiment"],
            "Model": results["model"],
            "Features": results["n_features"],
        })
        if view == "Hold-out test set":
            for k, name in metrics.items():
                tbl[name] = results[f"test_{k}"]
            tbl["Missed CKD"] = results["test_fn"].astype(int)
            tbl["False alarms"] = results["test_fp"].astype(int)
            note = "Scored once on 80 unseen records (50 CKD, 30 Not CKD)."
        else:
            for k, name in metrics.items():
                tbl[name] = results[f"cv_{k}_mean"]
            tbl["F1 std"] = results["cv_f1_std"]
            note = "Mean of stratified 5-fold cross-validation on 320 training records."
        tbl["Train time (s)"] = results["train_time_s"]
        fmt = {c: st.column_config.NumberColumn(format="%.3f")
               for c in [*metrics.values(), "F1 std", "Train time (s)"] if c in tbl}
        st.dataframe(tbl, hide_index=True, width="stretch", column_config=fmt)
        st.caption(note + " Models are ranked by CV recall, then F1 and ROC-AUC; "
                   "the test set is never used to choose a model.")

    st.markdown("#### Charts")
    p1, p2, p3, p4 = st.tabs(["Full vs selected features", "Test-set evaluation",
                              "Explainability", "Reliability"])
    with p1:
        figure("11_experiment_A_vs_B.png")
        c1, c2 = st.columns(2)
        with c1:
            figure("10_model_comparison_B.png")
        with c2:
            figure("10_model_comparison_A.png")
    with p2:
        c1, c2 = st.columns(2)
        with c1:
            figure("08_confusion_matrix_deployed.png")
        with c2:
            figure("09_roc_curves_B.png")
    with p3:
        c1, c2 = st.columns(2)
        with c1:
            figure("14_shap_summary.png")
        with c2:
            figure("07_feature_importance_permutation.png")
        c1, c2 = st.columns(2)
        with c1:
            figure("13_feature_selection_frequency.png")
        with c2:
            figure("07c_feature_importance_random_forest.png")
    with p4:
        c1, c2 = st.columns(2)
        with c1:
            figure("16_calibration_curve.png")
        with c2:
            figure("12_cv_stability.png")

# --------------------------------------------------------------------------- #
# Dataset insights
# --------------------------------------------------------------------------- #
with tab_data:
    df = load_clean()
    if df is not None:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Patient records", f"{len(df)}")
        k2.metric("Input features", f"{len(C.ALL_FEATURES)}", help="14 numeric, 10 categorical")
        k3.metric("CKD share", f"{df[C.TARGET].mean():.1%}", help=f"{int(df[C.TARGET].sum())} CKD records")
        k4.metric("Missing values", f"{df[C.ALL_FEATURES].isna().mean().mean():.1%}", help="After cleaning")

    d1, d2, d3, d4, d5 = st.tabs(["Overview", "Distributions", "Relationships", "Categorical", "Data explorer"])
    with d1:
        c1, c2 = st.columns(2)
        with c1:
            figure("01_class_distribution.png")
        with c2:
            figure("00_missing_values.png")
    with d2:
        figure("06b_key_markers_by_class.png")
        c1, c2 = st.columns(2)
        with c1:
            figure("02_age_histogram.png")
        with c2:
            figure("03_boxplot_creatinine_bp.png")
    with d3:
        figure("06_scatter_indicators.png")
        c1, _ = st.columns([3, 1])
        with c1:
            figure("05_correlation_heatmap.png")
    with d4:
        figure("04_countplot_categorical.png")
    with d5:
        if df is not None:
            view_df = df.copy()
            view_df.insert(0, "Diagnosis", view_df.pop(C.TARGET).map({1: "CKD", 0: "Not CKD"}))
            pick = st.segmented_control("Diagnosis", ["All", "CKD", "Not CKD"], default="All",
                                        key="explorer_filter") or "All"
            if pick != "All":
                view_df = view_df[view_df["Diagnosis"] == pick]
            view_df = view_df.rename(columns={f: C.FEATURE_INFO[f]["label"] for f in C.ALL_FEATURES})
            st.dataframe(view_df, width="stretch", height=420)
            st.caption(f"{len(view_df)} records shown. Blank cells are missing values.")
            st.download_button("Download as CSV", view_df.to_csv(index=False),
                               file_name="kidney_disease_cleaned.csv", mime="text/csv",
                               icon=":material/download:")

# --------------------------------------------------------------------------- #
# About
# --------------------------------------------------------------------------- #
with tab_about:
    a1, a2 = st.columns([3, 2], gap="large")
    with a1:
        st.markdown(f"""
### About this project
KidneyIQ is an undergraduate Data Science project that applies the full machine-learning
workflow to real clinical data: cleaning, exploratory analysis, visualisation, leakage-free modelling,
model comparison, feature selection and explainable AI.

**Method**
1. **Data:** UCI Chronic Kidney Disease dataset, 400 records and 24 features with missing values.
2. **Leakage-free pipeline:** imputation, encoding, scaling and feature selection are fitted on training folds only.
3. **Models:** Logistic Regression, Decision Tree, Random Forest and SVM, compared with stratified 5-fold
   cross-validation plus an 80/20 hold-out test set.
4. **Experiment A vs B:** all 24 features against the top {C.N_SELECTED_FEATURES} raw features, selected inside every CV fold.
5. **Selection rule:** recall first, because a missed CKD case is the costliest screening error.
6. **Explainability:** calibrated probabilities explained with SHAP and permutation importance.

**Limitations.** The dataset is small and comes from a single centre. Near-perfect scores are typical for
it and do not imply clinical validity. No external validation has been performed.
""")
    with a2:
        with st.container(border=True):
            st.markdown("**Model card**")
            card = pd.DataFrame({
                "Item": ["Algorithm", "Experiment", "Inputs", "Calibration", "Training records",
                         "Test records", "CV recall", "CV F1-score", "Test recall", "Test ROC-AUC", "Generated"],
                "Value": [dm["model"], "B · Selected features",
                          ", ".join(C.FEATURE_INFO[f]["label"] for f in features),
                          dm["calibration"], str(meta["n_train"]), str(meta["n_test"]),
                          f"{m['cv_recall_mean']:.3f} ± {m['cv_recall_std']:.3f}",
                          f"{m['cv_f1_mean']:.3f} ± {m['cv_f1_std']:.3f}",
                          f"{m['test_recall']:.3f}", f"{m['test_roc_auc']:.3f}", meta["generated_at"]],
            })
            st.dataframe(card, hide_index=True, width="stretch",
                         column_config={"Item": st.column_config.TextColumn(width="small"),
                                        "Value": st.column_config.TextColumn(width="large")})
        st.markdown(f":material/link: Dataset: [UCI Machine Learning Repository]({C.UCI_URL})")

st.markdown(
    f"""<div class="kc-footer"><span>KidneyIQ · Data Science Semester Project</span>
<span>{DISCLAIMER}</span></div>""",
    unsafe_allow_html=True,
)
