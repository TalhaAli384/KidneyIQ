"""All project figures (Matplotlib + Seaborn), with one consistent visual style."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe; notebooks still display returned figures
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from . import config as C

# Validated categorical palette (slots 1-4, fixed order, never cycled)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
CLASS_COLORS = {"Not CKD": BLUE, "CKD": ORANGE}
MODEL_COLORS = {"Logistic Regression": BLUE, "Decision Tree": ORANGE,
                "Random Forest": AQUA, "SVM": YELLOW}
EXP_COLORS = {"A: All features": BLUE, "B: Selected features": ORANGE}
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", ["#f4f9ff", "#cce3fd", "#84b9f3",
                                                          "#338ced", "#1b64be", "#0f3f7d"])
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#1b64be", "#84b9f3", "#efefef",
                                                                "#f19a9a", "#c42b2c"])


def set_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlelocation": "left",
        "font.size": 10.5, "legend.frameon": False, "lines.linewidth": 2,
    })


set_style()


def save(fig, name: str, out_dir: Path = C.FIG_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path)
    return path


def _with_class(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["Diagnosis"] = d[C.TARGET].map({0: "Not CKD", 1: "CKD"})
    return d


# --------------------------------------------------------------------------- #
# EDA figures
# --------------------------------------------------------------------------- #
def plot_missing_values(df: pd.DataFrame):
    miss = (df[C.ALL_FEATURES].isna().mean() * 100).sort_values()
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh([C.label(f) for f in miss.index], miss.values, color=BLUE, height=0.7)
    for i, v in enumerate(miss.values):
        if v > 0:
            ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9, color=TEXT_2)
    ax.set_xlabel("Missing values (% of records)")
    ax.set_title("Missing values per feature")
    ax.grid(axis="y", visible=False)
    return fig


def plot_class_distribution(df: pd.DataFrame):
    d = _with_class(df)
    counts = d["Diagnosis"].value_counts().reindex(["Not CKD", "CKD"])
    fig, ax = plt.subplots(figsize=(6, 4.2))
    bars = ax.bar(counts.index, counts.values, color=[BLUE, ORANGE], width=0.55)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 4, f"{v}  ({v / counts.sum():.0%})",
                ha="center", fontsize=10.5)
    ax.set_ylabel("Number of patient records")
    ax.set_title("1 · Class distribution: CKD vs Not CKD")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.grid(axis="x", visible=False)
    return fig


def plot_age_histogram(df: pd.DataFrame):
    d = _with_class(df)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(d, x="age", hue="Diagnosis", hue_order=["Not CKD", "CKD"],
                 palette=CLASS_COLORS, bins=18, multiple="layer", alpha=0.55,
                 edgecolor="white", linewidth=1, ax=ax)
    ax.set_xlabel(C.label("age"))
    ax.set_ylabel("Number of records")
    ax.set_title("2 · Patient age distribution by diagnosis")
    return fig


def plot_boxplots(df: pd.DataFrame, features=("sc", "bp")):
    d = _with_class(df)
    fig, axes = plt.subplots(1, len(features), figsize=(5.2 * len(features), 4.6))
    for ax, f in zip(np.atleast_1d(axes), features):
        sns.boxplot(d, saturation=1, x="Diagnosis", y=f, hue="Diagnosis", order=["Not CKD", "CKD"],
                    palette=CLASS_COLORS, width=0.5, fliersize=3, linewidth=1.2,
                    legend=False, ax=ax)
        ax.set_ylabel(C.label(f))
        ax.set_xlabel("")
        ax.set_title(C.FEATURE_INFO[f]["label"])
        if f == "sc":
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_ylabel(C.label(f) + " — log scale")
    fig.suptitle("3 · Serum creatinine and blood pressure by diagnosis",
                 x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout()
    return fig


def plot_feature_by_class(df: pd.DataFrame, features=("hemo", "bgr", "al", "sg")):
    """Distribution of key clinical markers for each class (violin/strip)."""
    d = _with_class(df)
    n = len(features)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.4))
    for ax, f in zip(np.atleast_1d(axes), features):
        if f in C.ORDINAL_FEATURES:
            ct = pd.crosstab(d[f], d["Diagnosis"]).reindex(columns=["Not CKD", "CKD"]).fillna(0)
            ct.plot(kind="bar", color=[BLUE, ORANGE], width=0.75, ax=ax, legend=False,
                    edgecolor="white", linewidth=1)
            ax.set_ylabel("Number of records")
            ax.tick_params(axis="x", rotation=0)
            ax.grid(axis="x", visible=False)
        else:
            sns.violinplot(d, saturation=1, x="Diagnosis", y=f, hue="Diagnosis", order=["Not CKD", "CKD"],
                           palette=CLASS_COLORS, inner="quartile", cut=0, linewidth=1,
                           legend=False, ax=ax)
            ax.set_ylabel(C.label(f))
        ax.set_xlabel(C.FEATURE_INFO[f]["label"] if f in C.ORDINAL_FEATURES else "")
        ax.set_title(C.FEATURE_INFO[f]["label"])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CLASS_COLORS.values()]
    fig.legend(handles, CLASS_COLORS.keys(), loc="upper right", ncol=2)
    fig.suptitle("Key clinical markers by diagnosis", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    return fig


def plot_categorical_counts(df: pd.DataFrame):
    d = _with_class(df)
    feats = C.CATEGORICAL_FEATURES
    fig, axes = plt.subplots(2, 5, figsize=(17, 7), sharey=True)
    for ax, f in zip(axes.ravel(), feats):
        sns.countplot(d, saturation=1, x=f, hue="Diagnosis", hue_order=["Not CKD", "CKD"],
                      order=C.CATEGORY_LEVELS[f], palette=CLASS_COLORS, ax=ax,
                      edgecolor="white", linewidth=1)
        ax.set_title(C.FEATURE_INFO[f]["label"], fontsize=11)
        ax.set_xlabel("")
        ax.set_ylabel("Records")
        ax.grid(axis="x", visible=False)
        if ax.get_legend():
            ax.get_legend().remove()
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CLASS_COLORS.values()]
    fig.legend(handles, CLASS_COLORS.keys(), loc="upper right", ncol=2)
    fig.suptitle("4 · Categorical medical features by diagnosis", x=0.01, ha="left",
                 fontweight="bold", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def plot_correlation_heatmap(df: pd.DataFrame):
    cols = C.NUMERIC_FEATURES + [C.TARGET]
    corr = df[cols].corr(method="pearson")
    labels = [C.FEATURE_INFO.get(c, {}).get("label", "CKD (target)") for c in cols]
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, mask=mask, cmap=DIVERGING, vmin=-1, vmax=1, center=0,
                annot=True, fmt=".2f", annot_kws={"size": 7.5}, linewidths=1.5,
                linecolor="white", square=True, cbar_kws={"shrink": 0.7, "label": "Pearson r"},
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title("5 · Correlation between numerical features (and CKD target)")
    ax.grid(False)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    return fig


def plot_scatter(df: pd.DataFrame, pairs=(("hemo", "pcv"), ("hemo", "sc"), ("bu", "sc"))):
    d = _with_class(df)
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.4 * len(pairs), 4.6))
    for ax, (x, y) in zip(np.atleast_1d(axes), pairs):
        sns.scatterplot(d, x=x, y=y, hue="Diagnosis", hue_order=["Not CKD", "CKD"],
                        palette=CLASS_COLORS, s=36, alpha=0.75, edgecolor="white",
                        linewidth=0.6, ax=ax, legend=(ax is np.atleast_1d(axes)[0]))
        ax.set_xlabel(C.label(x))
        ax.set_ylabel(C.label(y))
        if y == "sc":
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    fig.suptitle("6 · Relationships between selected medical indicators", x=0.01,
                 ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Model figures
# --------------------------------------------------------------------------- #
def plot_feature_importance(imp: pd.DataFrame, value_col="importance_mean", err_col="importance_std",
                            title="7 · Feature importance (permutation, test set)", top=15,
                            xlabel="Mean drop in F1-score when feature is shuffled"):
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(d) + 1.4))
    ax.barh(d["label"], d[value_col], color=BLUE, height=0.65,
            xerr=d[err_col] if err_col and err_col in d else None,
            error_kw={"ecolor": TEXT_2, "elinewidth": 1, "capsize": 2})
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    return fig


def plot_confusion_matrix(y_true, y_pred, title="8 · Confusion matrix (hold-out test set)"):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4.4))
    sns.heatmap(cm, annot=False, cmap=SEQ_BLUE, cbar=False, linewidths=2, linecolor="white",
                xticklabels=C.CLASS_NAMES, yticklabels=C.CLASS_NAMES, ax=ax)
    names = [["True negative", "False positive"], ["False negative", "True positive"]]
    for i in range(2):
        for j in range(2):
            dark = cm[i, j] > cm.max() * 0.5
            ax.text(j + 0.5, i + 0.45, str(cm[i, j]), ha="center", va="center",
                    fontsize=20, fontweight="bold", color="white" if dark else TEXT)
            ax.text(j + 0.5, i + 0.68, names[i][j], ha="center", va="center",
                    fontsize=8.5, color="white" if dark else TEXT_2)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    return fig


def plot_roc_curves(fitted: dict, X_test, y_test, experiment: str,
                    title="9 · ROC curves (hold-out test set)"):
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color=TEXT_2, label="Chance (AUC = 0.50)")
    for (exp, name), pipe in fitted.items():
        if exp != experiment:
            continue
        proba = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax.plot(fpr, tpr, color=MODEL_COLORS[name],
                label=f"{name} (AUC = {roc_auc_score(y_test, proba):.3f})")
    ax.set_xlabel("False positive rate (1 − specificity)")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title(f"{title}\n{experiment}", fontsize=12)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.legend(loc="lower right")
    return fig


def _clipped_err(mean, sd):
    """Asymmetric error bars that never exceed the [0, 1] range of a metric."""
    mean, sd = np.asarray(mean, float), np.asarray(sd, float)
    return np.vstack([np.minimum(sd, mean), np.minimum(sd, 1 - mean)])


def plot_model_comparison(results: pd.DataFrame, experiment: str, prefix="cv",
                          title="10 · Model comparison"):
    """Dot-and-whisker chart (a zoomed axis is honest for dots, unlike truncated bars)."""
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    nice = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    sub = results[results["experiment"] == experiment].set_index("model")
    suffix = "_mean" if prefix == "cv" else ""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(metrics))
    for i, model in enumerate(MODEL_COLORS):
        if model not in sub.index:
            continue
        vals = np.array([sub.loc[model, f"{prefix}_{m}{suffix}"] for m in metrics], float)
        err = (_clipped_err(vals, [sub.loc[model, f"cv_{m}_std"] for m in metrics])
               if prefix == "cv" else None)
        ax.errorbar(x + (i - 1.5) * 0.17, vals, yerr=err, fmt="o", ms=8, color=MODEL_COLORS[model],
                    mec="white", mew=1.5, ecolor=MODEL_COLORS[model], elinewidth=2, capsize=0,
                    label=model)
    ax.set_xticks(x, nice)
    cols = [f"{prefix}_{m}{suffix}" for m in metrics]
    lo = float(np.nanmin(sub[cols].values))
    if prefix == "cv":
        lo = min(lo, float(np.nanmin(sub[cols].values - sub[[f"cv_{m}_std" for m in metrics]].values)))
    ax.set_ylim(max(0.0, np.floor((lo - 0.01) * 50) / 50), 1.004)
    ax.set_ylabel("Score (axis zoomed)")
    for xi in x[:-1]:
        ax.axvline(xi + 0.5, color=GRID, lw=1)
    src = "5-fold CV mean ± SD (training set)" if prefix == "cv" else "hold-out test set"
    ax.set_title(f"{title} — {experiment}, {src}", fontsize=12)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.grid(axis="x", visible=False)
    return fig


def plot_experiment_comparison(results: pd.DataFrame):
    """Experiment A vs B: CV recall / F1 / ROC-AUC (dots ± SD) and training time (bars)."""
    metrics = [("cv_recall_mean", "CV recall"), ("cv_f1_mean", "CV F1-score"),
               ("cv_roc_auc_mean", "CV ROC-AUC"), ("train_time_s", "Training time (s)")]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6), sharey=True)
    models = list(MODEL_COLORS)
    y = np.arange(len(models))
    score_cols = [c for c, _ in metrics[:3]]
    lo = float(min((results[c] - results[c.replace("_mean", "_std")]).min() for c in score_cols))
    lo = max(0.0, np.floor((lo - 0.005) * 50) / 50)
    for ax, (col, nice) in zip(axes, metrics):
        for j, (exp, color) in enumerate(EXP_COLORS.items()):
            sub = results[results["experiment"] == exp].set_index("model").reindex(models)
            pos = y + (j - 0.5) * 0.3
            if col == "train_time_s":
                ax.barh(pos, sub[col], 0.28, color=color, label=exp)
            else:
                ax.errorbar(sub[col], pos, xerr=_clipped_err(sub[col], sub[col.replace("_mean", "_std")]),
                            fmt="o", ms=8, color=color, mec="white", mew=1.5, ecolor=color,
                            elinewidth=2, capsize=0, label=exp)
        ax.set_yticks(y, models)
        ax.set_title(nice, fontsize=12)
        ax.grid(axis="y", visible=False)
        if col != "train_time_s":
            ax.set_xlim(lo, 1.003)
    axes[0].invert_yaxis()
    handles = [plt.Line2D([], [], marker="o", ls="", ms=8, color=c) for c in EXP_COLORS.values()]
    fig.legend(handles, EXP_COLORS.keys(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Experiment A (all 24 features) vs Experiment B (selected features)  ·  scores: 5-fold CV mean ± SD",
                 x=0.01, ha="left", fontweight="bold", fontsize=14)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def plot_cv_stability(folds: pd.DataFrame, metric="f1"):
    fig, ax = plt.subplots(figsize=(10, 4.6))
    sns.boxplot(folds, saturation=1, x="model", y=metric, hue="experiment", palette=EXP_COLORS,
                order=list(MODEL_COLORS), width=0.6, linewidth=1.1, fliersize=0, ax=ax)
    sns.stripplot(folds, x="model", y=metric, hue="experiment", palette=EXP_COLORS,
                  order=list(MODEL_COLORS), dodge=True, size=5, edgecolor="white",
                  linewidth=0.6, legend=False, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel(f"{metric.upper() if metric != 'f1' else 'F1-score'} per fold")
    ax.set_title("Model stability across 5 stratified CV folds")
    ax.legend(title="", loc="lower left")
    ax.grid(axis="x", visible=False)
    return fig


def plot_selection_frequency(freq: pd.Series, k: int):
    d = freq.sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(d) + 1.4))
    colors = [ORANGE if v >= 0.5 else "#c9c9c9" for v in d.values]
    ax.barh([C.label(f) for f in d.index], d.values * 100, color=colors, height=0.65)
    ax.set_xlabel("Selected in % of CV folds")
    ax.set_xlim(0, 105)
    ax.set_title(f"Feature selection stability (top-{k} raw features per fold)")
    ax.grid(axis="y", visible=False)
    return fig


def plot_shap_summary(shap_df: pd.DataFrame, X: pd.DataFrame, title="SHAP feature impact (test set)"):
    """Beeswarm-style summary: each dot is a patient; colour = feature value (blue low → red high)."""
    order = shap_df.abs().mean().sort_values(ascending=True).index.tolist()
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(order) + 1.6))
    rng = np.random.default_rng(C.RANDOM_STATE)
    for i, f in enumerate(order):
        vals = shap_df[f].values
        raw = X.loc[shap_df.index, f]
        if not pd.api.types.is_numeric_dtype(raw):
            levels = C.CATEGORY_LEVELS[f]
            num = raw.map({lv: k for k, lv in enumerate(levels)}).astype(float)
        else:
            num = raw.astype(float)
        rank = num.rank(pct=True).fillna(0.5).values
        jitter = rng.normal(0, 0.09, len(vals))
        ax.scatter(vals, np.full(len(vals), i) + jitter, c=rank, cmap=DIVERGING, vmin=0, vmax=1,
                   s=16, alpha=0.85, edgecolor="none")
    ax.axvline(0, color=TEXT_2, lw=1)
    ax.set_yticks(range(len(order)), [C.label(f) for f in order])
    ax.set_xlabel("SHAP value (impact on predicted probability of CKD)")
    ax.set_title(title)
    sm = plt.cm.ScalarMappable(cmap=DIVERGING)
    cb = fig.colorbar(sm, ax=ax, ticks=[0, 1], pad=0.02, aspect=30)
    cb.ax.set_yticklabels(["Low", "High"])
    cb.set_label("Feature value")
    ax.grid(axis="y", visible=False)
    return fig


def plot_shap_waterfall(contrib: pd.DataFrame, base: float, proba: float, top=10):
    d = contrib.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(d) + 1.6))
    colors = [ORANGE if v > 0 else BLUE for v in d["contribution"]]
    labels = [f"{lab} = {val}" for lab, val in zip(d["label"], d["value"])]
    ax.barh(labels, d["contribution"], color=colors, height=0.62)
    ax.axvline(0, color=TEXT_2, lw=1)
    ax.set_xlabel("Contribution to probability of CKD  (orange ↑ CKD · blue ↓ CKD)")
    ax.set_title(f"Why this prediction?  baseline {base:.2f} → prediction {proba:.2f}")
    ax.grid(axis="y", visible=False)
    return fig


def plot_calibration(y_true, proba_dict: dict, title="Probability calibration (hold-out test set)"):
    fig, ax = plt.subplots(figsize=(6, 5.4))
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color=TEXT_2, label="Perfectly calibrated")
    for (name, proba), color in zip(proba_dict.items(), [BLUE, ORANGE, AQUA, YELLOW]):
        frac, mean_pred = calibration_curve(y_true, proba, n_bins=6, strategy="quantile")
        ax.plot(mean_pred, frac, marker="o", ms=7, color=color, label=name)
    ax.set_xlabel("Mean predicted probability of CKD")
    ax.set_ylabel("Observed fraction with CKD")
    ax.set_title(title, fontsize=12)
    ax.legend(loc="upper left")
    return fig
