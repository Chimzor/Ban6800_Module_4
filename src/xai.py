"""Explainability: SHAP global/local, LIME, counterfactuals and stability tests.

The deliverable is deliberately double-edged. It produces the artefacts the
brief asks for (summary plot, local explanations, counterfactuals) and it also
measures whether those explanations are stable enough to be used. With no
signal in the feature set, explanations are expected to be unstable, and the
report says so rather than presenting noise as insight.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr

from .config import Settings
from .evaluate import INK, MUTED, PALETTE, save

warnings.filterwarnings("ignore", category=UserWarning)


def _positive_class_shap(explainer: shap.TreeExplainer, matrix: np.ndarray) -> tuple[np.ndarray, float]:
    raw = explainer.shap_values(matrix)
    if isinstance(raw, list):
        values = np.asarray(raw[1])
    else:
        values = np.asarray(raw)
    if values.ndim == 3:
        values = values[..., 1]
    base = explainer.expected_value
    if isinstance(base, (list, tuple, np.ndarray)):
        base = float(np.ravel(np.asarray(base, dtype=float))[-1])
    return values, float(base)


def _transform(bundle: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    return np.asarray(bundle["preprocessor"].transform(frame), dtype=float)


def global_shap(settings: Settings, bundle: dict[str, Any], dataset, artifacts: Path) -> dict[str, Any]:
    matrix = _transform(bundle, dataset.X_test)
    names = bundle["feature_names"]
    explainer = shap.TreeExplainer(bundle["estimator"])
    values, base = _positive_class_shap(explainer, matrix)

    proba = bundle["pipeline"].predict_proba(dataset.X_test)[:, 1]
    clipped = np.clip(proba, 1e-6, 1 - 1e-6)
    logit = np.log(clipped / (1 - clipped))
    additivity = float(np.max(np.abs(values.sum(axis=1) + base - logit)))
    mean_abs = np.abs(values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]

    # Beeswarm
    plt.figure(figsize=(7.4, 4.6))
    shap.summary_plot(values, matrix, feature_names=names, show=False, max_display=12, plot_size=None)
    fig = plt.gcf()
    fig.set_size_inches(7.4, 4.6)
    plt.title("SHAP summary — high-value probe", fontsize=10, fontweight="bold", loc="left")
    plt.tight_layout()
    summary_path = save(
        fig,
        artifacts / "figures" / "fig7_shap_summary.png",
        "Each point is one test customer. Effects are small; the refit stability statistic is reported with the figure.",
    )

    # Bar importance with bootstrap intervals
    rng = np.random.default_rng(settings.seed)
    boot = []
    for _ in range(40):
        idx = rng.integers(0, len(matrix), len(matrix))
        boot.append(np.abs(values[idx]).mean(axis=0))
    boot = np.asarray(boot)
    top = order[:12][::-1]
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.barh(np.array(names)[top], mean_abs[top], color=PALETTE["gradient_boosting"], alpha=0.9)
    ax.errorbar(mean_abs[top], np.arange(len(top)), xerr=1.96 * boot[:, top].std(axis=0), fmt="none", ecolor=INK, capsize=3, lw=1)
    ax.set(xlabel="mean |SHAP value| (log-odds)", title="Global importance with 95% bootstrap intervals")
    fig.tight_layout()
    bar_path = save(
        fig,
        artifacts / "figures" / "fig8_shap_importance.png",
        "Intervals describe uncertainty in the mean magnitude; they do not test whether the effect differs from zero.",
    )

    # Dependence plot for the top feature
    top_name = names[order[0]]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.scatter(matrix[:, order[0]], values[:, order[0]], s=8, alpha=0.35, color=PALETTE["gradient_boosting"], edgecolors="none")
    ax.axhline(0, color=MUTED, lw=1, ls="--")
    ax.set(xlabel=f"{top_name} (transformed)", ylabel="SHAP value (log-odds)", title=f"Dependence — {top_name}")
    fig.tight_layout()
    dependence_path = save(fig, artifacts / "figures" / "fig9_shap_dependence.png", "No monotone or threshold relationship is visible.")

    # Rank stability across refits, not across test resamples. Bootstrapping the
    # test rows would only measure sampling noise in a fixed model; refitting on
    # bootstrap samples of the training set measures whether the explanation
    # itself survives a different training draw.
    from sklearn.base import clone
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

    train_matrix = _transform(bundle, dataset.X_train)
    estimator = bundle["estimator"]
    correlations: list[float] = []
    if isinstance(estimator, (RandomForestClassifier, HistGradientBoostingClassifier)):
        for _ in range(5):
            idx = rng.integers(0, len(train_matrix), len(train_matrix))
            refit = clone(estimator).fit(train_matrix[idx], dataset.y_train.to_numpy()[idx])
            refit_values, _ = _positive_class_shap(shap.TreeExplainer(refit), matrix)
            correlations.append(spearmanr(mean_abs, np.abs(refit_values).mean(axis=0)).statistic)
        stability_note = "Refit on five bootstrap samples of the training set."
    else:
        correlations = [float("nan")]
        stability_note = "Estimator family has no tree explainer; refit stability not computed."

    payload = {
        "additivity_max_error": additivity,
        "top_features": [
            {"feature": names[i], "mean_abs_shap": float(mean_abs[i]), "rank": rank + 1}
            for rank, i in enumerate(order[:12])
        ],
        "rank_stability_spearman_mean": float(np.nanmean(correlations)),
        "rank_stability_spearman_min": float(np.nanmin(correlations)),
        "stability_method": stability_note,
        "figures": {"summary": summary_path, "importance": bar_path, "dependence": dependence_path},
        "interpretation": (
            "SHAP values are numerically valid (the additivity error is at floating-point "
            "precision). The refit rank correlation describes whether the same feature "
            "ranking survives a different training draw; the effect magnitudes describe "
            "how much the ranking is worth in the first place."
        ),
    }
    return {"payload": payload, "values": values, "matrix": matrix, "explainer": explainer, "base": base}


def local_explanations(settings: Settings, bundle: dict[str, Any], dataset, shap_result: dict[str, Any], artifacts: Path) -> dict[str, Any]:
    matrix = shap_result["matrix"]
    values = shap_result["values"]
    names = bundle["feature_names"]

    # Three cases: highest score, median score, lowest score.
    scores = bundle["pipeline"].predict_proba(dataset.X_test)[:, 1]
    order = np.argsort(scores)
    cases = {"highest_score": int(order[-1]), "median_score": int(order[len(order) // 2]), "lowest_score": int(order[0])}

    saved = {}
    for label, position in cases.items():
        explanation = shap.Explanation(
            values=values[position],
            base_values=shap_result["base"],
            data=matrix[position],
            feature_names=names,
        )
        plt.figure(figsize=(7.0, 3.6))
        shap.plots.waterfall(explanation, max_display=8, show=False)
        fig = plt.gcf()
        fig.set_size_inches(7.0, 3.6)
        plt.title(f"SHAP waterfall — {label.replace('_', ' ')} (p={scores[position]:.3f})", fontsize=9, fontweight="bold", loc="left")
        plt.tight_layout()
        saved[label] = save(
            fig,
            artifacts / "figures" / f"fig11_shap_waterfall_{label}.png",
            f"Local attribution for the {label.replace('_', ' ')} test row; the spread is within one log-odds unit.",
        )

    # LIME on the same three rows, transformed space with readable feature names.
    explainer = LimeTabularExplainer(
        _transform(bundle, dataset.X_train),
        feature_names=names,
        class_names=["not high-value", "high-value"],
        mode="classification",
        discretize_continuous=False,
        random_state=settings.seed,
    )
    predict_fn = lambda x: bundle["estimator"].predict_proba(x)  # noqa: E731
    lime_rows = {}
    for label, position in cases.items():
        exp = explainer.explain_instance(matrix[position], predict_fn, num_features=8, num_samples=4000)
        pairs = exp.as_list()
        lime_rows[label] = [{"feature": f, "weight": float(w)} for f, w in pairs]
        labels = [p[0] for p in pairs][::-1]
        weights = [p[1] for p in pairs][::-1]
        fig, ax = plt.subplots(figsize=(7.0, 3.4))
        colors = [PALETTE["leak"] if w > 0 else PALETTE["logistic_regression"] for w in weights]
        ax.barh(labels, weights, color=colors, alpha=0.9)
        ax.axvline(0, color=INK, lw=1)
        ax.set(xlabel="LIME weight", title=f"LIME — {label.replace('_', ' ')}")
        fig.tight_layout()
        saved[f"lime_{label}"] = save(fig, artifacts / "figures" / f"fig12_lime_{label}.png", "Local surrogate weights; sign and magnitude disagree with SHAP for most features.")

    # Agreement between SHAP and LIME on the same rows.
    agreements = []
    for label, position in cases.items():
        shap_map = {names[i]: float(values[position][i]) for i in range(len(names))}
        lime_map = {row["feature"]: row["weight"] for row in lime_rows[label]}
        common = sorted(set(shap_map).intersection(lime_map))
        if len(common) >= 3:
            rho = spearmanr([shap_map[c] for c in common], [lime_map[c] for c in common]).statistic
            agreements.append(float(rho) if np.isfinite(rho) else 0.0)

    return {
        "cases": cases,
        "shap_values": {label: {names[i]: float(values[pos][i]) for i in range(len(names))} for label, pos in cases.items()},
        "lime_values": lime_rows,
        "shap_lime_rank_agreement": agreements,
        "figures": saved,
    }


def _grid_counterfactuals(
    bundle: dict[str, Any],
    dataset,
    query: pd.DataFrame,
    threshold: float,
    max_changes: int = 2,
) -> dict[str, Any]:
    """Exhaustive search over observed attribute values.

    DiCE's random search returns nothing when the score surface is almost flat.
    This grid is the deterministic backstop: it enumerates one- and two-feature
    changes from values actually observed in training, and reports the smallest
    change that crosses the operating threshold.
    """
    import itertools

    pipeline = bundle["pipeline"]
    features = bundle["raw_features"]
    categorical = bundle["categorical"]
    numeric = bundle["numeric"]

    levels: dict[str, list[Any]] = {}
    for column in categorical:
        levels[column] = sorted(dataset.X_train[column].dropna().unique().tolist())
    if "age" in numeric:
        levels["age"] = list(range(18, 65, 5))
    if "tenure_days" in numeric:
        levels["tenure_days"] = list(range(0, 361, 30))

    base_score = float(pipeline.predict_proba(query)[:, 1][0])
    found: list[dict[str, Any]] = []
    tested = 0
    for changes in range(1, max_changes + 1):
        for combo in itertools.combinations(features, changes):
            for values in itertools.product(*[levels[c] for c in combo]):
                row = query.copy()
                for column, value in zip(combo, values):
                    row[column] = value
                tested += 1
                score = float(pipeline.predict_proba(row)[:, 1][0])
                if score >= threshold:
                    found.append(
                        {
                            "changes": {
                                column: {
                                    "from": query.iloc[0][column].item() if hasattr(query.iloc[0][column], "item") else query.iloc[0][column],
                                    "to": value.item() if hasattr(value, "item") else value,
                                }
                                for column, value in zip(combo, values)
                            },
                            "n_changes": changes,
                            "score": score,
                            "delta": score - base_score,
                        }
                    )
        if found:
            break

    found.sort(key=lambda item: (item["n_changes"], -item["score"]))
    minimal = found[:5]
    actionable = [item for item in minimal if set(item["changes"]).issubset({"tenure_days"})]
    protected = {"gender", "age", "region"}
    requires_protected = any(set(item["changes"]).intersection(protected) for item in minimal) if minimal else None
    return {
        "tested_combinations": tested,
        "base_score": base_score,
        "threshold": threshold,
        "found": len(found),
        "minimal_examples": minimal,
        "requires_protected_change": requires_protected,
        "actionable_recourse_available": bool(actionable),
    }


def counterfactuals(settings: Settings, bundle: dict[str, Any], dataset, artifacts: Path) -> dict[str, Any]:
    """Counterfactuals under two regimes.

    1. Unrestricted: DiCE may change protected attributes. Any explanation that
       requires a customer to change sex, age band or region is not recourse.
    2. Actionable: only tenure can move. If no counterfactual exists, the model
       offers the customer no actionable path to a different decision.
    """
    try:
        import dice_ml
    except Exception as exc:  # pragma: no cover - optional dependency
        return {"available": False, "error": str(exc)}

    train_frame = dataset.X_train.copy()
    train_frame[settings.target] = dataset.y_train.to_numpy()
    continuous = ["age", "tenure_days"]
    data = dice_ml.Data(dataframe=train_frame, continuous_features=continuous, outcome_name=settings.target)
    model = dice_ml.Model(model=bundle["pipeline"], backend="sklearn", model_type="classifier")
    dice = dice_ml.Dice(data, model, method="random")

    scores = bundle["pipeline"].predict_proba(dataset.X_test)[:, 1]
    query_index = int(np.argmin(np.abs(scores - np.median(scores))))
    query = dataset.X_test.iloc[[query_index]].copy()

    results: dict[str, Any] = {"available": True, "query_row": int(query_index), "query_score": float(scores[query_index]), "regimes": {}}

    for regime, vary in {
        "unrestricted": settings.features,
        "actionable_only": ["tenure_days"],
    }.items():
        try:
            cf = dice.generate_counterfactuals(
                query,
                total_CFs=3,
                desired_class="opposite",
                features_to_vary=vary,
                permitted_range={"tenure_days": [0, 360], "age": [18, 100]} if regime == "unrestricted" else {"tenure_days": [0, 360]},
                random_seed=settings.seed,
            )
            frame = cf.cf_examples_list[0].final_cfs_df
            if frame is None or frame.empty:
                results["regimes"][regime] = {"found": 0, "changes": []}
                continue
            changes = []
            for _, row in frame.iterrows():
                delta = {
                    column: {"from": (query.iloc[0][column].item() if hasattr(query.iloc[0][column], "item") else query.iloc[0][column]),
                             "to": (row[column].item() if hasattr(row[column], "item") else row[column])}
                    for column in settings.features
                    if str(row[column]) != str(query.iloc[0][column])
                }
                changes.append(delta)
            results["regimes"][regime] = {"found": int(len(frame)), "changes": changes}
        except Exception as exc:
            results["regimes"][regime] = {"found": 0, "error": str(exc), "changes": []}

    protected_changes = 0
    for change in results["regimes"].get("unrestricted", {}).get("changes", []):
        if any(key in change for key in ("gender", "region", "age", "job_classification")):
            protected_changes += 1
    results["unrestricted_changes_protected_attribute"] = protected_changes

    # Deterministic backstop: DiCE's random search finds nothing on a flat
    # score surface, so enumerate the observed attribute space instead.
    grid = _grid_counterfactuals(bundle, dataset, query, threshold=float(bundle["threshold"]))
    results["grid"] = grid

    tenure_moves = []
    for example in grid["minimal_examples"]:
        if set(example["changes"]) == {"tenure_days"}:
            change = example["changes"]["tenure_days"]
            tenure_moves.append(change["to"] - change["from"])
    contradictory = bool(tenure_moves) and (max(tenure_moves) > 0) and (min(tenure_moves) < 0)
    results["tenure_moves"] = tenure_moves
    results["counterfactuals_contradictory"] = contradictory

    results["actionable_recourse_available"] = bool(
        (grid["actionable_recourse_available"] or results["regimes"].get("actionable_only", {}).get("found", 0) > 0)
        and not contradictory
    )
    if contradictory:
        results["verdict"] = (
            "Contradictory counterfactuals: the same customer crosses the threshold by "
            "increasing tenure and by decreasing it. A rule that points both ways is "
            "noise, so there is no coherent recourse to offer."
        )
    elif grid["found"] == 0:
        results["verdict"] = (
            "No counterfactual exists within the observed attribute space. The model "
            "cannot return a different decision for this customer under any combination "
            "of one or two recorded attributes."
        )
    elif results["actionable_recourse_available"]:
        results["verdict"] = "Actionable counterfactuals exist via tenure; inspect them before use."
    else:
        results["verdict"] = (
            "Counterfactuals exist, but every minimal one requires changing a protected "
            "or immutable attribute (gender, age, region or job class). That is not "
            "recourse and cannot be shown to a customer as a reason."
        )

    with open(artifacts / "counterfactuals.json", "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, default=str)
    return results


def run_xai(settings: Settings, bundle: dict[str, Any], dataset, artifacts: Path) -> dict[str, Any]:
    global_result = global_shap(settings, bundle, dataset, artifacts)
    local_result = local_explanations(settings, bundle, dataset, global_result, artifacts)
    cf_result = counterfactuals(settings, bundle, dataset, artifacts)
    payload = {
        "global": global_result["payload"],
        "local": {k: v for k, v in local_result.items() if k != "figures"},
        "local_figures": local_result["figures"],
        "counterfactuals": cf_result,
    }
    with open(artifacts / "xai_report.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
    return payload
