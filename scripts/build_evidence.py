"""Build human-readable evidence from the JSON artefacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)

TRAINING = json.loads((ARTIFACTS / "training_results.json").read_text())
FAIRNESS = json.loads((ARTIFACTS / "fairness_report.json").read_text())
SENSITIVITY = json.loads((ARTIFACTS / "sensitivity_report.json").read_text())


def fairness_markdown() -> str:
    lines = [
        "# Fairness Metrics Report — BAN6800 Module 4",
        "",
        "**Model:** gradient-boosting high-value probe, version 0.1.0 — **withheld**.",
        "",
        f"**Operating threshold:** {FAIRNESS['threshold']:.3f} (capacity-matched: top 25% of the validation score distribution).",
        "",
        "**Evaluation set:** 774 held-out test rows. Selection rates carry 95% bootstrap intervals.",
        "",
        "## Summary",
        "",
        "| Attribute | Demographic parity difference | DP ratio | Equalized odds difference | DI min/max | Breach (0.80–1.25) |",
        "|---|---|---|---|---|---|",
    ]
    for attribute, block in FAIRNESS["attributes"].items():
        ratio = block["disparate_impact_ratio_min_max"]
        breach = "Yes" if ratio < 0.80 or ratio > 1.25 else "No"
        lines.append(
            f"| {attribute} | {block['demographic_parity_difference']:.3f} | "
            f"{block['demographic_parity_ratio']:.3f} | {block['equalized_odds_difference']:.3f} | "
            f"{ratio:.3f} | {breach} |"
        )

    for attribute, block in FAIRNESS["attributes"].items():
        lines += [
            "",
            f"## {attribute.replace('_', ' ').title()}",
            "",
            f"Reference group: **{block['reference_group']}**. "
            f"Underpowered groups (<100 test rows): {', '.join(block['underpowered_groups']) or 'none'}.",
            "",
            "| Group | n | Selection rate | 95% CI | TPR | FPR | Prevalence | DI vs reference |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for group in block["groups"]:
            lines.append(
                f"| {group['group']} | {group['n']} | {group['selection_rate']:.3f} | "
                f"{group['selection_rate_ci_lower']:.3f}–{group['selection_rate_ci_upper']:.3f} | "
                f"{group['tpr']:.3f} | {group['fpr']:.3f} | {group['prevalence']:.3f} | "
                f"{group['impact_ratio_vs_reference']:.3f} |"
            )

    lines += [
        "",
        "## Mitigation",
        "",
        "`ThresholdOptimizer` (demographic parity, balanced accuracy) was fitted on the training split and applied to test.",
        "",
        "| Attribute | Accuracy before | Accuracy after | DP difference before | DP difference after | EO difference before | EO difference after |",
        "|---|---|---|---|---|---|---|",
    ]
    for attribute, block in FAIRNESS["mitigation"].items():
        if "before" not in block:
            continue
        before, after = block["before"], block["after"]
        lines.append(
            f"| {attribute} | {before['accuracy']:.3f} | {after['accuracy']:.3f} | "
            f"{before['dp_difference']:.3f} | {after['dp_difference']:.3f} | "
            f"{before['equalized_odds_difference']:.3f} | {after['equalized_odds_difference']:.3f} |"
        )

    lines += [
        "",
        "## Interpretation",
        "",
        "Gender is inside the Module 1 band. Age band fails narrowly, and both extreme groups are underpowered. "
        "Region fails decisively: Northern Ireland is selected at 9.6% and Wales at 38.5% at the same threshold.",
        "",
        "The breach is not evidence that region predicts high-value status. It is evidence that a capacity-constrained "
        "cut-off amplifies small, noise-driven score differences into a distributive decision. Mitigation reduces the "
        "region gap but costs roughly 13 accuracy points and does not fix equalized odds. For a model with no signal, "
        "the defensible action is to withhold it rather than to post-process it.",
        "",
        "Figures: `fig13_fairness_selection.png`, `fig14_fairness_impact.png`.",
        "",
    ]
    return "\n".join(lines)


def mlflow_evidence() -> str:
    runs = pd.read_csv(ARTIFACTS / "mlflow_runs.csv")
    keep = [c for c in runs.columns if c.startswith("metrics.") or c in ("tags.mlflow.runName", "run_id", "status")]
    runs = runs[keep].copy()
    runs.columns = [c.replace("metrics.", "").replace("tags.mlflow.runName", "run_name") for c in runs.columns]
    order = ["run_name", "test_roc_auc", "cv_auc", "test_pr_auc", "test_brier", "test_accuracy", "test_selection_rate", "permutation_p", "status", "run_id"]
    runs = runs[[c for c in order if c in runs.columns]]

    styled = runs.style.format(
        {
            "test_roc_auc": "{:.4f}",
            "cv_auc": "{:.4f}",
            "test_pr_auc": "{:.4f}",
            "test_brier": "{:.4f}",
            "test_accuracy": "{:.4f}",
            "test_selection_rate": "{:.4f}",
            "permutation_p": "{:.4f}",
        },
        na_rep="—",
    ).set_caption("MLflow runs — BAN6800-M4-validation")
    (ARTIFACTS / "mlflow_runs.html").write_text(styled.to_html(), encoding="utf-8")

    # Table image for the appendix.
    fig, ax = plt.subplots(figsize=(11.5, 2.4))
    ax.axis("off")
    display = runs.copy()
    for column in display.columns:
        if display[column].dtype.kind == "f":
            display[column] = display[column].map(lambda v: f"{v:.4f}" if pd.notna(v) else "—")
    display["run_id"] = display["run_id"].str[:8]
    table = ax.table(
        cellText=display.values,
        colLabels=[c.replace("_", " ") for c in display.columns],
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1, 1.5)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#1F3864")
            cell.set_text_props(color="white", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#F2F4F7")
    plt.title("MLflow experiment BAN6800-M4-validation — four tracked runs", fontsize=9, loc="left", fontweight="bold")
    plt.tight_layout()
    fig.savefig(ARTIFACTS / "figures" / "fig16_mlflow_runs.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# MLflow evidence",
        "",
        f"**Tracking URI:** `sqlite:///mlruns/mlflow.db`",
        "",
        "**Experiment:** `BAN6800-M4-validation`",
        "",
        "**Registered model:** `ban6800_high_value_probe`, version 1, alias `withheld`.",
        "",
        "## Runs",
        "",
        "| Run | Test AUC | CV AUC | Test PR-AUC | Brier | Accuracy | Selection rate | Permutation p | Status |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, row in runs.iterrows():
        def fmt(value, digits=4):
            return f"{value:.{digits}f}" if pd.notna(value) and isinstance(value, float) else ("—" if pd.isna(value) else str(value))

        lines.append(
            f"| {row.get('run_name', '—')} | {fmt(row.get('test_roc_auc'))} | {fmt(row.get('cv_auc'))} | "
            f"{fmt(row.get('test_pr_auc'))} | {fmt(row.get('test_brier'))} | {fmt(row.get('test_accuracy'))} | "
            f"{fmt(row.get('test_selection_rate'))} | {fmt(row.get('permutation_p'))} | {row.get('status', '—')} |"
        )
    lines += [
        "",
        "The `naive-with-balance-LEAKAGE` run is retained deliberately. It shows what the headline metric "
        "would have been if balance had been left in the feature set.",
        "",
        "To browse: `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5001` from the project root.",
        "",
        "Figure: `fig16_mlflow_runs.png`.",
        "",
    ]
    return "\n".join(lines)


(DOCS / "FAIRNESS_REPORT.md").write_text(fairness_markdown(), encoding="utf-8")
(DOCS / "MLFLOW_EVIDENCE.md").write_text(mlflow_evidence(), encoding="utf-8")
print("wrote docs/FAIRNESS_REPORT.md, docs/MLFLOW_EVIDENCE.md, artifacts/mlflow_runs.html, fig16")
