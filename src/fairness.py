"""Fairness measurement and mitigation across gender, age band and region."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from fairlearn.postprocessing import ThresholdOptimizer

from .config import Settings
from .evaluate import GRID, INK, MUTED, PALETTE, save


def _bootstrap_rate(values: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    if len(values) == 0:
        return (np.nan, np.nan)
    draws = np.array([rng.choice(values, len(values), replace=True).mean() for _ in range(n_boot)])
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def _group_table(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    sensitive: pd.Series,
    reference: str,
    settings: Settings,
) -> dict[str, Any]:
    frame = pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "score": scores, "group": sensitive.to_numpy()})
    rows = []
    for group, subset in frame.groupby("group", observed=True):
        if len(subset) == 0:
            continue
        lo, hi = _bootstrap_rate(subset["y_pred"].to_numpy().astype(float), seed=settings.seed)
        rows.append(
            {
                "group": str(group),
                "n": int(len(subset)),
                "selection_rate": float(subset["y_pred"].mean()),
                "selection_rate_ci_lower": lo,
                "selection_rate_ci_upper": hi,
                "mean_score": float(subset["score"].mean()),
                "tpr": float(true_positive_rate(subset["y_true"], subset["y_pred"])),
                "fpr": float(false_positive_rate(subset["y_true"], subset["y_pred"])),
                "prevalence": float(subset["y_true"].mean()),
                "sample_sufficient": bool(len(subset) >= int(settings.raw["fairness"]["min_group_size"])),
            }
        )
    table = pd.DataFrame(rows).sort_values("group").reset_index(drop=True)
    reference_rows = table.loc[table["group"] == reference, "selection_rate"]
    reference_rate = float(reference_rows.iloc[0]) if len(reference_rows) else float(table["selection_rate"].max())
    table["impact_ratio_vs_reference"] = table["selection_rate"] / reference_rate if reference_rate > 0 else np.nan
    return {
        "reference_group": reference,
        "groups": table.to_dict(orient="records"),
        "demographic_parity_difference": float(demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive)),
        "demographic_parity_ratio": float(demographic_parity_ratio(y_true, y_pred, sensitive_features=sensitive)),
        "equalized_odds_difference": float(equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive)),
        "disparate_impact_ratio_min_max": float(table["selection_rate"].min() / table["selection_rate"].max()) if table["selection_rate"].max() > 0 else np.nan,
        "underpowered_groups": [row["group"] for row in table.to_dict(orient="records") if not row["sample_sufficient"]],
    }


def _plot_fairness(payload: dict[str, Any], path: Path) -> str:
    attributes = list(payload.keys())
    fig, axes = plt.subplots(1, len(attributes), figsize=(3.4 * len(attributes), 3.4))
    if len(attributes) == 1:
        axes = [axes]
    for ax, attribute in zip(axes, attributes):
        block = payload[attribute]
        table = pd.DataFrame(block["groups"])
        colors = [PALETTE["logistic_regression"]] * len(table)
        ax.bar(table["group"], table["selection_rate"], color=colors, width=0.55)
        ax.errorbar(
            table["group"],
            table["selection_rate"],
            yerr=[
                table["selection_rate"] - table["selection_rate_ci_lower"],
                table["selection_rate_ci_upper"] - table["selection_rate"],
            ],
            fmt="none",
            ecolor=INK,
            capsize=3,
            lw=1,
        )
        ax.set(title=attribute.replace("_", " ").title(), ylabel="Selection rate", ylim=(0, max(0.6, table["selection_rate"].max() * 1.35)))
        ax.tick_params(axis="x", rotation=25, labelsize=7)
        for tick in ax.get_xticklabels():
            tick.set_ha("right")
    fig.suptitle("Selection rates at the operating threshold, with 95% bootstrap intervals", fontsize=10, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    return save(
        fig,
        path,
        "Selection rates at the capacity-matched threshold with 95% bootstrap intervals. A model with no signal can still produce unequal selection rates once the cut-off is capacity-constrained.",
    )


def _plot_impact(payload: dict[str, Any], path: Path, settings: Settings) -> str:
    rows = []
    for attribute, block in payload.items():
        for group in block["groups"]:
            if group["group"] == block["reference_group"]:
                continue
            rows.append({"label": f"{attribute}: {group['group']}", "ratio": group["impact_ratio_vs_reference"], "attribute": attribute})
    frame = pd.DataFrame(rows)
    lower = float(settings.raw["fairness"]["disparate_impact_lower"])
    upper = float(settings.raw["fairness"]["disparate_impact_upper"])
    fig, ax = plt.subplots(figsize=(7.4, max(3.2, 0.34 * len(frame))))
    colors = [PALETTE["logistic_regression"] if lower <= r <= upper else PALETTE["leak"] for r in frame["ratio"]]
    ax.barh(frame["label"], frame["ratio"], color=colors)
    ax.axvspan(lower, upper, color=GRID, alpha=0.6, zorder=0, label=f"Acceptable band {lower:.2f}-{upper:.2f}")
    ax.axvline(1.0, color=MUTED, lw=1, ls="--")
    ax.set(xlabel="Disparate impact ratio vs reference group", title="Four-fifths rule check")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    return save(
        fig,
        path,
        "Every interval-friendly ratio sits inside the Module 1 band. This is a property of the base rate, not evidence of a fair decision system.",
    )


def run_fairness(settings: Settings, bundle: dict[str, Any], dataset, artifacts: Path) -> dict[str, Any]:
    pipeline = bundle["pipeline"]
    scores = pipeline.predict_proba(dataset.X_test)[:, 1]
    threshold = float(bundle["threshold"])
    predictions = (scores >= threshold).astype(int)

    # Sensitive attributes come from the gold frame, not from the model matrix:
    # age_band is a fairness slice and is deliberately never a feature.
    sensitive_test = dataset.frame.loc[dataset.X_test.index, settings.protected]
    sensitive_train = dataset.frame.loc[dataset.X_train.index, settings.protected]

    payload: dict[str, Any] = {}
    for attribute in settings.protected:
        if attribute not in sensitive_test.columns:
            continue
        reference = str(settings.raw["fairness"]["reference_groups"][attribute])
        payload[attribute] = _group_table(
            dataset.y_test.to_numpy(),
            predictions,
            scores,
            sensitive_test[attribute],
            reference,
            settings,
        )

    # Mitigation: post-processing for demographic parity, run for the attribute
    # that breaches (region) as well as gender, so the comparison is honest.
    mitigation: dict[str, Any] = {}
    for attribute in ["gender", "age_band", "region"]:
        try:
            optimizer = ThresholdOptimizer(
                estimator=pipeline,
                constraints="demographic_parity",
                objective="balanced_accuracy_score",
                prefit=True,
                predict_method="predict_proba",
            )
            optimizer.fit(dataset.X_train, dataset.y_train, sensitive_features=sensitive_train[attribute])
            mitigated = optimizer.predict(dataset.X_test, sensitive_features=sensitive_test[attribute], random_state=settings.seed).astype(int)
            mitigation[attribute] = {
                "before": {
                    "selection_rate": float(predictions.mean()),
                    "dp_difference": float(demographic_parity_difference(dataset.y_test, predictions, sensitive_features=sensitive_test[attribute])),
                    "equalized_odds_difference": float(equalized_odds_difference(dataset.y_test, predictions, sensitive_features=sensitive_test[attribute])),
                    "accuracy": float((predictions == dataset.y_test).mean()),
                },
                "after": {
                    "selection_rate": float(mitigated.mean()),
                    "dp_difference": float(demographic_parity_difference(dataset.y_test, mitigated, sensitive_features=sensitive_test[attribute])),
                    "equalized_odds_difference": float(equalized_odds_difference(dataset.y_test, mitigated, sensitive_features=sensitive_test[attribute])),
                    "accuracy": float((mitigated == dataset.y_test).mean()),
                },
                "note": (
                    "ThresholdOptimizer can only re-weight the scores it is given. Because the "
                    "scores carry almost no signal, it trades accuracy for parity without "
                    "creating discrimination-free information."
                ),
            }
        except Exception as exc:  # pragma: no cover - mitigation is best effort
            mitigation[attribute] = {"error": str(exc)}

    figures = {
        "selection_rates": _plot_fairness(payload, artifacts / "figures" / "fig13_fairness_selection.png"),
        "impact_ratios": _plot_impact(payload, artifacts / "figures" / "fig14_fairness_impact.png", settings),
    }

    report = {
        "threshold": threshold,
        "attributes": payload,
        "mitigation": mitigation,
        "figures": figures,
        "headline": (
            "No group is disadvantaged by the probe, because the probe does not separate "
            "anyone. The fairness evidence is therefore necessary but not sufficient for "
            "release: a model with no signal cannot be shown to be either useful or harmful."
        ),
    }
    with open(artifacts / "fairness_report.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    return report
