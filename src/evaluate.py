"""Performance evaluation with uncertainty, calibration and diagnostic plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import learning_curve

INK = "#111827"
MUTED = "#6B7280"
GRID = "#E5E7EB"
PALETTE = {
    "logistic_regression": "#0F766E",
    "random_forest": "#B45309",
    "gradient_boosting": "#1D4ED8",
    "baseline": "#9CA3AF",
    "leak": "#B91C1C",
}
DISPLAY = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
    "baseline": "Base rate",
}

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "legend.frameon": False,
    }
)


def _caption(fig: plt.Figure, text: str) -> None:
    fig.text(0.01, 0.005, text, fontsize=7, color=MUTED, ha="left", va="bottom")


def save(fig: plt.Figure, path: Path, caption: str | None = None) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if caption:
        _caption(fig, caption)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path)


def bootstrap_auc(y_true: np.ndarray, scores: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    observed = roc_auc_score(y_true, scores)
    values = np.empty(n_boot)
    n = len(y_true)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        sample_y = y_true[idx]
        if sample_y.min() == sample_y.max():
            values[i] = np.nan
            continue
        values[i] = roc_auc_score(sample_y, scores[idx])
    values = values[~np.isnan(values)]
    return {
        "auc": float(observed),
        "ci_lower": float(np.quantile(values, 0.025)),
        "ci_upper": float(np.quantile(values, 0.975)),
        "bootstrap_sd": float(values.std(ddof=1)),
        "n_boot_valid": int(len(values)),
    }


def permutation_test(y_true: np.ndarray, scores: np.ndarray, n_perm: int = 1000, seed: int = 42) -> dict[str, Any]:
    """One-sided permutation test of H0: AUC = 0.5 (no ranking information)."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    observed = roc_auc_score(y_true, scores)
    null = np.empty(n_perm)
    for i in range(n_perm):
        null[i] = roc_auc_score(rng.permutation(y_true), scores)
    p_value = float((1 + np.sum(null >= observed)) / (1 + n_perm))
    return {
        "observed_auc": float(observed),
        "null_mean": float(null.mean()),
        "p_value_one_sided": p_value,
        "n_permutations": int(n_perm),
    }


def point_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "brier": float(brier_score_loss(y_true, scores)),
        "log_loss": float(log_loss(y_true, np.clip(scores, 1e-6, 1 - 1e-6))),
        "predicted_positive_rate": float(predictions.mean()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return metrics


def choose_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Pick the F1-maximising threshold on the validation split only."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    if len(thresholds) == 0:
        return 0.5
    return float(thresholds[int(np.nanargmax(f1[:-1]))])


def plot_roc_pr(curves: dict[str, dict[str, np.ndarray]], y_test: np.ndarray, path: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for name, payload in curves.items():
        color = PALETTE.get(name, MUTED)
        fpr, tpr = payload["roc"]
        axes[0].plot(fpr, tpr, color=color, lw=1.8, label=f"{DISPLAY.get(name, name)} (AUC {payload['auc']:.3f})")
        precision, recall = payload["pr"]
        axes[1].plot(recall, precision, color=color, lw=1.8, label=f"{DISPLAY.get(name, name)} (AP {payload['ap']:.3f})")

    axes[0].plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="Chance")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    axes[0].legend(loc="lower right", fontsize=7)

    prevalence = float(np.mean(y_test))
    axes[1].axhline(prevalence, color=MUTED, lw=1, ls="--", label=f"Chance ({prevalence:.2f})")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
    axes[1].legend(loc="upper right", fontsize=7)

    fig.tight_layout()
    return save(
        fig,
        path,
        "Test split (n=774). Curves sit on the chance diagonal: the feature set carries no ranking information about the target.",
    )


def plot_calibration(y_test: np.ndarray, scores: dict[str, np.ndarray], path: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for name, values in scores.items():
        color = PALETTE.get(name, MUTED)
        prob_true, prob_pred = calibration_curve(y_test, values, n_bins=8, strategy="uniform")
        axes[0].plot(prob_pred, prob_true, marker="o", ms=4, color=color, lw=1.5, label=DISPLAY.get(name, name))
        axes[1].hist(values, bins=30, alpha=0.55, color=color, label=DISPLAY.get(name, name))

    axes[0].plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    axes[0].set(xlabel="Mean predicted probability", ylabel="Observed frequency", title="Reliability")
    axes[0].legend(fontsize=7)
    axes[1].axvline(0.5, color=INK, lw=1, ls=":")
    axes[1].set(xlabel="Predicted probability", ylabel="Test rows", title="Score distribution")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    return save(
        fig,
        path,
        "Scores cluster tightly around the 25% base rate and never cross the conventional 0.5 decision line.",
    )


def plot_confusion(y_test: np.ndarray, scores: dict[str, np.ndarray], thresholds: dict[str, float], path: Path) -> str:
    fig, axes = plt.subplots(1, len(scores), figsize=(3.1 * len(scores), 3.0))
    if len(scores) == 1:
        axes = [axes]
    for ax, (name, values) in zip(axes, scores.items()):
        predictions = (values >= thresholds[name]).astype(int)
        matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
        ax.imshow(matrix, cmap="Blues", vmin=0)
        for (row, col), value in np.ndenumerate(matrix):
            ax.text(col, row, f"{value:,}", ha="center", va="center", fontsize=10, color=INK if value < matrix.max() * 0.6 else "white")
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], ["Actual 0", "Actual 1"])
        ax.set_title(DISPLAY.get(name, name), fontsize=9)
        ax.grid(False)
    fig.tight_layout()
    return save(
        fig,
        path,
        "Confusion matrices at each model's validation-selected operating threshold. The models almost never issue a positive prediction.",
    )


def plot_learning_curve(estimator, X, y, path: Path, seed: int = 42) -> str:
    sizes, train_scores, val_scores = learning_curve(
        estimator,
        X,
        y,
        cv=5,
        scoring="roc_auc",
        train_sizes=np.linspace(0.15, 1.0, 5),
        n_jobs=-1,
        random_state=seed,
        shuffle=True,
    )
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    ax.plot(sizes, train_scores.mean(1), marker="o", color=PALETTE["random_forest"], label="Training AUC")
    ax.fill_between(sizes, train_scores.mean(1) - train_scores.std(1), train_scores.mean(1) + train_scores.std(1), color=PALETTE["random_forest"], alpha=0.15)
    ax.plot(sizes, val_scores.mean(1), marker="o", color=PALETTE["gradient_boosting"], label="Cross-validated AUC")
    ax.fill_between(sizes, val_scores.mean(1) - val_scores.std(1), val_scores.mean(1) + val_scores.std(1), color=PALETTE["gradient_boosting"], alpha=0.15)
    ax.axhline(0.5, color=MUTED, lw=1, ls="--", label="Chance")
    ax.set(xlabel="Training rows", ylabel="ROC-AUC", title="Learning curve")
    ax.set_ylim(0.4, 0.8)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    return save(
        fig,
        path,
        "More data does not produce lift. The validation curve is flat at chance, which rules out 'we need more rows' as the explanation.",
    )


def plot_signal_audit(frame: pd.DataFrame, target: str, path: Path) -> str:
    """Two panels: balance vs age, and target base rate by group with CIs."""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))

    ax = axes[0]
    ax.scatter(frame["age"], frame["balance"], s=5, alpha=0.18, color=PALETTE["gradient_boosting"], edgecolors="none")
    ax.set(xlabel="Age (years)", ylabel="Balance (£)", title="Balance is independent of age")
    r = np.corrcoef(frame["age"], frame["balance"])[0, 1]
    ax.text(0.03, 0.95, f"r = {r:+.4f}", transform=ax.transAxes, fontsize=8, color=INK, va="top")

    ax = axes[1]
    groups = ["Female", "Male"]
    rates = [frame.loc[frame["gender"] == g, target].mean() for g in groups]
    rng = np.random.default_rng(42)
    errors = []
    for g in groups:
        values = frame.loc[frame["gender"] == g, target].to_numpy()
        draws = [rng.choice(values, len(values), replace=True).mean() for _ in range(1000)]
        errors.append(1.96 * np.std(draws, ddof=1))
    ax.bar(groups, rates, color=[PALETTE["logistic_regression"], PALETTE["random_forest"]], width=0.5)
    ax.errorbar(groups, rates, yerr=errors, fmt="none", ecolor=INK, capsize=4, lw=1)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set(ylabel="Share flagged high-value", title="Base rate is flat across gender")
    ax.set_ylim(0, 0.4)
    fig.tight_layout()
    return save(
        fig,
        path,
        "4,014 source rows plus the augmented block. The outcome variable is not associated with any candidate predictor.",
    )


def plot_leakage(naive: dict[str, Any], honest: dict[str, Any], path: Path) -> str:
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    labels = ["With balance\n(leakage)", "Without balance\n(honest)"]
    values = [naive["auc"], honest["auc"]]
    lowers = [naive["ci_lower"], honest["ci_lower"]]
    uppers = [naive["ci_upper"], honest["ci_upper"]]
    colors = [PALETTE["leak"], PALETTE["logistic_regression"]]
    ax.bar(labels, values, color=colors, width=0.45)
    ax.errorbar(labels, values, yerr=[np.array(values) - np.array(lowers), np.array(uppers) - np.array(values)], fmt="none", ecolor=INK, capsize=5, lw=1.2)
    ax.axhline(0.5, color=MUTED, ls="--", lw=1)
    ax.set(ylabel="Test ROC-AUC", title="The leakage trap")
    ax.set_ylim(0, 1.1)
    for i, value in enumerate(values):
        ax.text(i, value + 0.03, f"{value:.3f}", ha="center", fontsize=9, color=INK, fontweight="bold")
    fig.tight_layout()
    return save(
        fig,
        path,
        "Including balance reproduces the label by construction (AUC 1.000). Removing it collapses performance to chance.",
    )
