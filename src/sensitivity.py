"""Sensitivity analysis and stability monitoring hooks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import Settings
from .evaluate import INK, MUTED, PALETTE, save

BANDS = [(0.0, 0.40, "low"), (0.40, 0.75, "medium"), (0.75, 1.01, "high")]


def band(score: float) -> str:
    for lower, upper, label in BANDS:
        if lower <= score < upper:
            return label
    return "high"


def population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges = np.unique(edges)
    edges[0] = -np.inf
    edges[-1] = np.inf
    expected_counts = np.histogram(expected, edges)[0] / len(expected)
    actual_counts = np.histogram(actual, edges)[0] / len(actual)
    expected_counts = np.clip(expected_counts, 1e-6, None)
    actual_counts = np.clip(actual_counts, 1e-6, None)
    return float(np.sum((actual_counts - expected_counts) * np.log(actual_counts / expected_counts)))


def _score(pipeline, frame: pd.DataFrame) -> np.ndarray:
    return pipeline.predict_proba(frame)[:, 1]


def run_sensitivity(settings: Settings, bundle: dict[str, Any], dataset, artifacts: Path) -> dict[str, Any]:
    pipeline = bundle["pipeline"]
    threshold = float(bundle["threshold"])
    base_scores = _score(pipeline, dataset.X_test)

    scenarios: list[dict[str, Any]] = []

    def record(name: str, perturbed: pd.DataFrame) -> None:
        scores = _score(pipeline, perturbed)
        delta = scores - base_scores
        flips = ((base_scores >= threshold) != (scores >= threshold))
        band_changes = np.array([band(a) != band(b) for a, b in zip(base_scores, scores)])
        scenarios.append(
            {
                "scenario": name,
                "mean_delta": float(delta.mean()),
                "mean_abs_delta": float(np.abs(delta).mean()),
                "max_abs_delta": float(np.abs(delta).max()),
                "decision_flip_rate": float(flips.mean()),
                "band_change_rate": float(band_changes.mean()),
            }
        )

    for shift in (-10, -5, 5, 10):
        perturbed = dataset.X_test.copy()
        perturbed["age"] = (perturbed["age"] + shift).clip(18, 100)
        record(f"age {shift:+d} years", perturbed)

    for shift in (-90, -30, 30, 90):
        perturbed = dataset.X_test.copy()
        perturbed["tenure_days"] = (perturbed["tenure_days"] + shift).clip(0, 365)
        record(f"tenure {shift:+d} days", perturbed)

    for column, alternatives in {
        "gender": ["Male", "Female"],
        "region": ["England", "Scotland", "Wales", "Northern Ireland"],
        "job_classification": ["White Collar", "Blue Collar", "Other"],
    }.items():
        for value in alternatives:
            perturbed = dataset.X_test.copy()
            perturbed[column] = value
            record(f"{column} -> {value}", perturbed)

    frame = pd.DataFrame(scenarios)
    train_scores = _score(pipeline, dataset.X_train)
    psi = population_stability_index(train_scores, base_scores)

    # Near-constant output diagnostics.
    spread = {
        "score_min": float(base_scores.min()),
        "score_p05": float(np.quantile(base_scores, 0.05)),
        "score_median": float(np.median(base_scores)),
        "score_p95": float(np.quantile(base_scores, 0.95)),
        "score_max": float(base_scores.max()),
        "score_sd": float(base_scores.std(ddof=1)),
        "share_within_0_05_of_base_rate": float((np.abs(base_scores - dataset.y_test.mean()) <= 0.05).mean()),
    }

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
    ordered = frame.sort_values("mean_abs_delta")
    axes[0].barh(ordered["scenario"], ordered["mean_abs_delta"], color=PALETTE["gradient_boosting"])
    axes[0].set(xlabel="Mean |delta probability|", title="Score sensitivity to plausible input changes")
    axes[0].tick_params(axis="y", labelsize=6)

    axes[1].hist(base_scores, bins=40, color=PALETTE["logistic_regression"], alpha=0.85)
    axes[1].axvline(threshold, color=PALETTE["leak"], lw=1.5, ls="--", label=f"Operating threshold {threshold:.2f}")
    axes[1].axvline(0.40, color=MUTED, lw=1, ls=":", label="Medium-risk band 0.40")
    axes[1].set(xlabel="Predicted probability", ylabel="Test rows", title="Output is compressed near the base rate")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    figure = save(
        fig,
        artifacts / "figures" / "fig15_sensitivity.png",
        "Perturbations move scores by up to five points, but the cut-off sits inside the noise band, so up to a third of decisions flip.",
    )

    report = {
        "scenarios": frame.to_dict(orient="records"),
        "max_mean_abs_delta": float(frame["mean_abs_delta"].max()),
        "max_decision_flip_rate": float(frame["decision_flip_rate"].max()),
        "psi_train_vs_test": psi,
        "psi_threshold": float(settings.raw["monitoring"]["psi_threshold"]),
        "psi_status": "stable" if psi < float(settings.raw["monitoring"]["psi_threshold"]) else "drift",
        "score_spread": spread,
        "figure": figure,
        "interpretation": (
            "Robustness and usefulness are different properties. The probe is insensitive to "
            "large input changes in probability space, yet a third of decisions flip because "
            "the operating threshold sits inside the noise band. A low PSI here signals a "
            "flat model, not a stable one."
        ),
    }
    with open(artifacts / "sensitivity_report.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    return report
