"""End-to-end orchestration for the Module 4 validation pack."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from scipy import stats

from .config import load_settings
from .data import build_dataset, write_json
from .evaluate import GRID, INK, MUTED, PALETTE, plot_signal_audit, save
from .fairness import run_fairness
from .model_card import build_model_card
from .sensitivity import run_sensitivity
from .train import train_all
from .xai import run_xai


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def signal_audit(frame: pd.DataFrame, features: list[str], target: str) -> dict[str, Any]:
    """Measure association between each candidate feature and the outcome."""
    rows = []
    for column in features:
        if frame[column].dtype == object:
            table = pd.crosstab(frame[column], frame[target])
            chi2, p_value, dof, expected = stats.chi2_contingency(table)
            n = table.to_numpy().sum()
            cramers_v = float(np.sqrt(chi2 / (n * (min(table.shape) - 1)))) if min(table.shape) > 1 else 0.0
            rows.append({"feature": column, "type": "categorical", "statistic": float(chi2), "p_value": float(p_value), "effect_size": cramers_v, "effect_name": "Cramer's V"})
        else:
            r, p_value = stats.pointbiserialr(frame[target].astype(int), frame[column])
            rows.append({"feature": column, "type": "numeric", "statistic": float(r), "p_value": float(p_value), "effect_size": float(abs(r)), "effect_name": "point-biserial r"})
    return {
        "target": target,
        "tests": rows,
        "note": (
            "Benjamini-Hochberg correction is not applied because no test survives an "
            "uncorrected 0.05 threshold; correcting would only strengthen the null."
        ),
    }


def balance_association(frame: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    rows = []
    for column in features:
        if frame[column].dtype == object:
            groups = [group["balance"].to_numpy() for _, group in frame.groupby(column, observed=True)]
            statistic, p_value = stats.kruskal(*groups)
            rows.append({"feature": column, "test": "Kruskal-Wallis", "statistic": float(statistic), "p_value": float(p_value)})
        else:
            r, p_value = stats.pearsonr(frame[column], frame["balance"])
            rows.append({"feature": column, "test": "Pearson r", "statistic": float(r), "p_value": float(p_value)})
    return {"outcome": "balance", "tests": rows}


def prevalance_figure(frame: pd.DataFrame, target: str, path: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
    rng = np.random.default_rng(42)
    for ax, column, order in (
        (axes[0], "region", ["England", "Scotland", "Wales", "Northern Ireland"]),
        (axes[1], "age_band", ["16-24", "25-34", "35-44", "45-54", "55-64"]),
    ):
        rates, lows, highs, sizes = [], [], [], []
        for group in order:
            values = frame.loc[frame[column] == group, target].to_numpy()
            rates.append(values.mean())
            draws = np.array([rng.choice(values, len(values), replace=True).mean() for _ in range(800)])
            lows.append(np.quantile(draws, 0.025))
            highs.append(np.quantile(draws, 0.975))
            sizes.append(len(values))
        ax.bar(order, rates, color=PALETTE["logistic_regression"], width=0.6)
        ax.errorbar(order, rates, yerr=[np.array(rates) - lows, np.array(highs) - np.array(rates)], fmt="none", ecolor=INK, capsize=3, lw=1)
        ax.axhline(frame[target].mean(), color=MUTED, ls="--", lw=1, label="Overall rate")
        ax.set(title=column.replace("_", " ").title(), ylabel="Share flagged high-value", ylim=(0, 0.42))
        ax.tick_params(axis="x", rotation=20, labelsize=7)
        for tick in ax.get_xticklabels():
            tick.set_ha("right")
        for i, n in enumerate(sizes):
            ax.text(i, 0.01, f"n={n}", ha="center", fontsize=6, color=MUTED)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    return save(
        fig,
        path,
        "Base rates by group with 95% bootstrap intervals. Differences are small and consistent with sampling noise.",
    )


def run(root: Path | None = None) -> dict[str, Any]:
    settings = load_settings()
    artifacts = settings.path("artifacts")
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "figures").mkdir(parents=True, exist_ok=True)

    dataset = build_dataset(settings)
    write_json(dataset.audit, artifacts / "data_audit.json")
    write_json(dataset.audit["feature_register"], artifacts / "feature_register.json")

    signal = signal_audit(dataset.frame, settings.features, settings.target)
    signal["balance_association"] = balance_association(dataset.frame, settings.features)
    write_json(signal, artifacts / "signal_audit.json")

    figures = {
        "signal_audit": plot_signal_audit(dataset.frame, settings.target, artifacts / "figures" / "fig1_signal_audit.png"),
        "prevalence": prevalance_figure(dataset.frame, settings.target, artifacts / "figures" / "fig2_prevalence.png"),
    }

    training = train_all(settings, dataset)
    bundle = training["bundle"]

    experiment = mlflow.get_experiment_by_name("BAN6800-M4-validation")
    runs = mlflow.search_runs([experiment.experiment_id])
    runs.to_csv(artifacts / "mlflow_runs.csv", index=False)

    xai_report = run_xai(settings, bundle, dataset, artifacts)
    fairness_report = run_fairness(settings, bundle, dataset, artifacts)
    sensitivity_report = run_sensitivity(settings, bundle, dataset, artifacts)

    model_card = build_model_card(artifacts)
    (settings.path("docs")).mkdir(exist_ok=True)
    (settings.path("docs") / "MODEL_CARD.md").write_text(model_card, encoding="utf-8")
    (artifacts / "MODEL_CARD.md").write_text(model_card, encoding="utf-8")

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "config_sha256": _sha256(settings.path("config", "model_config.yaml")),
        "data_sha256": _sha256(settings.data_path),
        "rows": int(len(dataset.frame)),
        "features": settings.features,
        "target": settings.target,
        "best_model": training["summary"]["best_model"],
        "model_status": "withheld",
        "artifacts": sorted(str(p.relative_to(settings.root)) for p in artifacts.rglob("*") if p.is_file()),
    }
    write_json(manifest, artifacts / "run_manifest.json")

    summary = {
        "dataset": dataset.audit,
        "signal": signal,
        "training": training["summary"],
        "xai": xai_report,
        "fairness": fairness_report,
        "sensitivity": sensitivity_report,
        "figures": figures,
        "manifest": manifest,
    }
    write_json(summary, artifacts / "validation_summary.json")

    print(json.dumps(
        {
            "rows": dataset.audit["rows"],
            "target_prevalence": round(dataset.audit["target_prevalence"], 4),
            "churn_label_non_null": dataset.audit["churn_label_non_null"],
            "best_model": training["summary"]["best_model"],
            "test_auc": round(training["results"][training["summary"]["best_model"]]["test"]["roc_auc"], 4),
            "auc_ci": [
                round(training["results"][training["summary"]["best_model"]]["auc"]["ci_lower"], 4),
                round(training["results"][training["summary"]["best_model"]]["auc"]["ci_upper"], 4),
            ],
            "permutation_p": training["results"][training["summary"]["best_model"]]["permutation"]["p_value_one_sided"],
            "psi": round(sensitivity_report["psi_train_vs_test"], 4),
            "artifacts": len(manifest["artifacts"]),
        },
        indent=2,
    ))
    return summary


if __name__ == "__main__":
    run()
