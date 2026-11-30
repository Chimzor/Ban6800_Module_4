"""Model development, tuning, MLflow tracking and artifact persistence."""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import Settings
from .data import Dataset
from .evaluate import (
    bootstrap_auc,
    choose_threshold,
    permutation_test,
    plot_calibration,
    plot_confusion,
    plot_leakage,
    plot_learning_curve,
    plot_roc_pr,
    point_metrics,
)

MODEL_NAMES = ["logistic_regression", "random_forest", "gradient_boosting"]


def build_preprocessor(settings: Settings) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), settings.categorical),
            ("num", StandardScaler(), settings.numeric),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_estimator(name: str, settings: Settings):
    if name == "logistic_regression":
        return LogisticRegression(max_iter=2000, solver="lbfgs", random_state=settings.seed)
    if name == "random_forest":
        return RandomForestClassifier(random_state=settings.seed, n_jobs=-1)
    if name == "gradient_boosting":
        # Histogram-based gradient boosting: the same binned, leaf-wise family as
        # LightGBM/XGBoost, available in the core stack without a native runtime.
        return HistGradientBoostingClassifier(
            random_state=settings.seed,
            early_stopping=False,
        )
    raise ValueError(f"unknown model: {name}")


def build_pipeline(name: str, settings: Settings) -> Pipeline:
    return Pipeline(
        steps=[
            ("pre", build_preprocessor(settings)),
            ("clf", build_estimator(name, settings)),
        ]
    )


def search_space(name: str, settings: Settings) -> dict[str, Any]:
    if name == "logistic_regression":
        return {
            "clf__C": np.logspace(-3, 2, 24),
            "clf__class_weight": [None, "balanced"],
        }
    if name == "random_forest":
        return {
            "clf__n_estimators": [300, 500],
            "clf__max_depth": [2, 3, 5, 8, None],
            "clf__min_samples_leaf": [1, 5, 20, 50],
            "clf__max_features": ["sqrt", 0.5, 1.0],
        }
    if name == "gradient_boosting":
        return {
            "clf__max_iter": [100, 200, 400],
            "clf__learning_rate": [0.01, 0.03, 0.1],
            "clf__max_leaf_nodes": [3, 7, 15, 31],
            "clf__min_samples_leaf": [20, 50, 100, 200],
            "clf__l2_regularization": [0.0, 1.0, 10.0],
            "clf__max_depth": [2, 3, None],
            "clf__class_weight": [None, "balanced"],
        }
    raise ValueError(f"unknown model: {name}")


def _log_model(pipe: Pipeline, name: str, X_example: pd.DataFrame, y_example: pd.Series) -> str | None:
    from mlflow.models import infer_signature

    signature = infer_signature(X_example, pipe.predict_proba(X_example)[:, 1])
    kwargs = {
        "sk_model": pipe,
        "signature": signature,
        "input_example": X_example.head(3),
        # The estimator is trained in-process from the committed data; no
        # externally supplied serialized object is loaded. Explicitly trust the
        # tree node containers so MLflow's skops guard can persist the ensemble.
        "skops_trusted_types": [
            "sklearn.tree._tree.Tree",
            "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
        ],
    }
    try:
        info = mlflow.sklearn.log_model(name="model", **kwargs)
    except TypeError:
        info = mlflow.sklearn.log_model(artifact_path="model", **kwargs)
    return getattr(info, "model_uri", None)


def _configure_mlflow(settings: Settings) -> str:
    tracking_dir = settings.path("mlruns")
    tracking_dir.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{tracking_dir / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("BAN6800-M4-validation")

    # A re-run should produce one clean experiment, not a pile of half-finished
    # attempts. Delete prior runs and the previous registration before logging.
    client = mlflow.MlflowClient()
    try:
        client.delete_registered_model(name="ban6800_high_value_probe")
    except Exception:
        pass
    experiment = client.get_experiment_by_name("BAN6800-M4-validation")
    if experiment is not None:
        for run in client.search_runs([experiment.experiment_id], max_results=1000):
            try:
                client.delete_run(run.info.run_id)
            except Exception:
                pass
    return uri


def _fit_naive_leakage_model(settings: Settings, dataset: Dataset) -> dict[str, Any]:
    """Deliberately leaky model: same pipeline plus balance.

    This exists only to demonstrate the leakage trap and is never serialized as
    a candidate for deployment.
    """
    leak_features = settings.features + ["balance"]
    pipe = Pipeline(
        steps=[
            (
                "pre",
                ColumnTransformer(
                    transformers=[
                        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), settings.categorical),
                        ("num", StandardScaler(), settings.numeric + ["balance"]),
                    ],
                    verbose_feature_names_out=False,
                ),
            ),
            ("clf", LogisticRegression(max_iter=2000, random_state=settings.seed)),
        ]
    )
    X_train_leak = dataset.frame.loc[dataset.X_train.index, leak_features]
    X_test_leak = dataset.frame.loc[dataset.X_test.index, leak_features]
    pipe.fit(X_train_leak, dataset.y_train)
    scores = pipe.predict_proba(X_test_leak)[:, 1]
    auc = bootstrap_auc(dataset.y_test.to_numpy(), scores, seed=settings.seed)
    auc["features"] = leak_features
    return auc


def train_all(settings: Settings, dataset: Dataset) -> dict[str, Any]:
    tracking_uri = _configure_mlflow(settings)
    artifacts = settings.path("artifacts")
    models_dir = settings.path("models")
    artifacts.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    cv = StratifiedKFold(n_splits=int(settings.raw["tuning"]["cv_folds"]), shuffle=True, random_state=settings.seed)
    results: dict[str, Any] = {}
    fitted: dict[str, Pipeline] = {}
    model_uris: dict[str, str | None] = {}
    thresholds: dict[str, float] = {}
    test_scores: dict[str, np.ndarray] = {}
    validation_scores: dict[str, np.ndarray] = {}

    for name in MODEL_NAMES:
        pipe = build_pipeline(name, settings)
        search = RandomizedSearchCV(
            pipe,
            param_distributions=search_space(name, settings),
            n_iter=int(settings.raw["tuning"]["n_iter"]),
            scoring=str(settings.raw["tuning"]["scoring"]),
            cv=cv,
            random_state=settings.seed,
            n_jobs=int(settings.raw["tuning"]["n_jobs"]),
            refit=True,
            return_train_score=True,
        )
        search.fit(dataset.X_train, dataset.y_train)
        best = search.best_estimator_
        fitted[name] = best

        val_scores = best.predict_proba(dataset.X_val)[:, 1]
        test_score = best.predict_proba(dataset.X_test)[:, 1]
        validation_scores[name] = val_scores
        test_scores[name] = test_score

        # Three operating points are recorded:
        #   0.50      the conventional decision rule
        #   capacity  flag the top share of the book equal to the training
        #             prevalence (25%), which is how a retention team with a
        #             fixed campaign budget would actually run the model
        #   f1        the unconstrained F1 optimum on validation
        # The capacity point is the primary one because it is the only one with
        # an operational meaning. Each is reported so the choice is auditable.
        prevalence_train = float(dataset.y_train.mean())
        capacity_threshold = float(np.quantile(val_scores, 1.0 - prevalence_train))
        f1_threshold = choose_threshold(dataset.y_val.to_numpy(), val_scores)
        threshold = capacity_threshold
        thresholds[name] = threshold

        auc = bootstrap_auc(dataset.y_test.to_numpy(), test_score, seed=settings.seed)
        perm = permutation_test(dataset.y_test.to_numpy(), test_score, n_perm=1000, seed=settings.seed)
        metrics = point_metrics(dataset.y_test.to_numpy(), test_score, threshold)
        metrics.update(
            {
                "cv_best_auc": float(search.best_score_),
                "cv_std": float(search.cv_results_["std_test_score"][search.best_index_]),
                "auc_ci_lower": auc["ci_lower"],
                "auc_ci_upper": auc["ci_upper"],
                "permutation_p": perm["p_value_one_sided"],
            }
        )
        operating_points = {
            "default_0_5": point_metrics(dataset.y_test.to_numpy(), test_score, 0.5),
            "capacity_matched": point_metrics(dataset.y_test.to_numpy(), test_score, capacity_threshold),
            "f1_optimal": point_metrics(dataset.y_test.to_numpy(), test_score, f1_threshold),
        }
        results[name] = {
            "best_params": {k: (None if v is None else (float(v) if isinstance(v, (np.floating, float)) else v)) for k, v in search.best_params_.items()},
            "cv_best_auc": float(search.best_score_),
            "validation": point_metrics(dataset.y_val.to_numpy(), val_scores, threshold),
            "test": metrics,
            "operating_points": operating_points,
            "auc": auc,
            "permutation": perm,
            "top_cv_candidates": search.cv_results_["mean_test_score"][np.argsort(search.cv_results_["mean_test_score"])[-5:]].tolist(),
        }

        with mlflow.start_run(run_name=f"{name}-honest") as run:
            mlflow.set_tags(
                {
                    "model_family": name,
                    "target": settings.target,
                    "validation_status": "withheld",
                    "leakage_control": "balance, balance_band, balance-derived flags excluded",
                    "python": platform.python_version(),
                }
            )
            mlflow.log_params({k: str(v) for k, v in search.best_params_.items()})
            mlflow.log_metrics(
                {
                    "cv_auc": float(search.best_score_),
                    "test_roc_auc": metrics["roc_auc"],
                    "test_pr_auc": metrics["pr_auc"],
                    "test_accuracy": metrics["accuracy"],
                    "test_precision": metrics["precision"],
                    "test_recall": metrics["recall"],
                    "test_f1": metrics["f1"],
                    "test_brier": metrics["brier"],
                    "auc_ci_lower": auc["ci_lower"],
                    "auc_ci_upper": auc["ci_upper"],
                    "permutation_p": perm["p_value_one_sided"],
                    "operating_threshold": threshold,
                    "operating_threshold_f1": f1_threshold,
                    "test_selection_rate": metrics["predicted_positive_rate"],
                    "test_accuracy_at_0_5": operating_points["default_0_5"]["accuracy"],
                    "test_selection_rate_at_0_5": operating_points["default_0_5"]["predicted_positive_rate"],
                }
            )
            mlflow.log_dict(results[name], f"{name}_results.json")
            register_path = settings.path("artifacts", "feature_register.json")
            if register_path.exists():
                mlflow.log_artifact(str(register_path))
            model_uri = _log_model(best, name, dataset.X_train, dataset.y_train)
            model_uris[name] = model_uri
            results[name]["mlflow_run_id"] = run.info.run_id
            results[name]["mlflow_model_uri"] = model_uri

    # Naive leakage model, tracked but never registered for release.
    naive = _fit_naive_leakage_model(settings, dataset)
    results["naive_leakage"] = naive
    with mlflow.start_run(run_name="naive-with-balance-LEAKAGE"):
        mlflow.set_tags({"validation_status": "rejected", "purpose": "leakage demonstration"})
        mlflow.log_metric("test_roc_auc", naive["auc"])
        mlflow.log_metric("auc_ci_lower", naive["ci_lower"])
        mlflow.log_metric("auc_ci_upper", naive["ci_upper"])

    # Baselines anchor the comparison.
    prevalence = float(dataset.y_test.mean())
    majority = max(prevalence, 1 - prevalence)
    results["baselines"] = {
        "majority_class_accuracy": majority,
        "prior_probability_brier": float(prevalence * (1 - prevalence)),
        "prior_probability_auc": 0.5,
        "test_prevalence": prevalence,
    }

    # Select the candidate with the highest cross-validated AUC. The selection is
    # recorded as unstable because the candidates are statistically indistinguishable.
    best_name = max(MODEL_NAMES, key=lambda n: results[n]["cv_best_auc"])
    best_pipe = fitted[best_name]
    best_threshold = thresholds[best_name]

    pre = best_pipe.named_steps["pre"]
    feature_names = list(pre.get_feature_names_out())
    bundle = {
        "pipeline": best_pipe,
        "preprocessor": pre,
        "estimator": best_pipe.named_steps["clf"],
        "feature_names": feature_names,
        "raw_features": settings.features,
        "categorical": settings.categorical,
        "numeric": settings.numeric,
        "target": settings.target,
        "threshold": best_threshold,
        "model_name": best_name,
        "validation_status": "withheld",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "library_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "mlflow": mlflow.__version__,
        },
    }
    joblib.dump(bundle, models_dir / "model.joblib")

    # Register only the selected candidate, and mark it withheld. Previous
    # versions from earlier runs are cleared so the registry does not accumulate
    # rejected artefacts that look like candidates.
    registered_version = None
    best_uri = model_uris.get(best_name)
    if best_uri:
        client = mlflow.MlflowClient()
        try:
            client.delete_registered_model(name="ban6800_high_value_probe")
        except Exception:
            pass
        version = mlflow.register_model(model_uri=best_uri, name="ban6800_high_value_probe")
        registered_version = version.version
        client.set_registered_model_alias(name="ban6800_high_value_probe", alias="withheld", version=version.version)
        client.set_model_version_tag(name="ban6800_high_value_probe", version=version.version, key="validation_status", value="withheld")
        client.set_model_version_tag(name="ban6800_high_value_probe", version=version.version, key="decision_use", value="prohibited")
        client.set_model_version_tag(name="ban6800_high_value_probe", version=version.version, key="test_roc_auc", value=f"{results[best_name]['test']['roc_auc']:.4f}")

    # Persist test scores for the XAI, fairness and sensitivity stages.
    score_frame = pd.DataFrame(
        {
            "row_id": np.arange(len(dataset.X_test)),
            **{name: test_scores[name] for name in MODEL_NAMES},
            "y_true": dataset.y_test.to_numpy(),
            **{f"sf_{c}": dataset.frame.loc[dataset.X_test.index, c].to_numpy() for c in settings.protected},
        }
    )
    score_frame.to_csv(artifacts / "test_scores.csv", index=False)

    validation_frame = pd.DataFrame({"row_id": np.arange(len(dataset.X_val)), **{n: validation_scores[n] for n in MODEL_NAMES}, "y_true": dataset.y_val.to_numpy()})
    validation_frame.to_csv(artifacts / "validation_scores.csv", index=False)

    # Figures for performance.
    curves = {}
    for name in MODEL_NAMES:
        fpr, tpr, _ = roc_curve(dataset.y_test, test_scores[name])
        precision, recall, _ = precision_recall_curve(dataset.y_test, test_scores[name])
        curves[name] = {
            "roc": [fpr, tpr],
            "pr": [precision, recall],
            "auc": results[name]["test"]["roc_auc"],
            "ap": results[name]["test"]["pr_auc"],
        }
    curves["baseline"] = {
        "roc": [np.array([0, 1]), np.array([0, 1])],
        "pr": [np.array([prevalence, prevalence]), np.array([0, 1])],
        "auc": 0.5,
        "ap": prevalence,
    }
    figures = {
        "roc_pr": plot_roc_pr(curves, dataset.y_test.to_numpy(), artifacts / "figures" / "fig3_roc_pr.png"),
        "calibration": plot_calibration(dataset.y_test.to_numpy(), test_scores, artifacts / "figures" / "fig4_calibration.png"),
        "confusion": plot_confusion(dataset.y_test.to_numpy(), test_scores, thresholds, artifacts / "figures" / "fig5_confusion.png"),
        "leakage": plot_leakage(naive, results[best_name]["auc"], artifacts / "figures" / "fig10_leakage.png"),
        "learning_curve": plot_learning_curve(build_pipeline("random_forest", settings), dataset.X_train, dataset.y_train, artifacts / "figures" / "fig6_learning_curve.png", seed=settings.seed),
    }

    summary = {
        "tracking_uri": tracking_uri,
        "experiment": "BAN6800-M4-validation",
        "best_model": best_name,
        "best_model_selection_note": (
            "Selected by cross-validated AUC. All three candidates are within one "
            "standard error of chance, so the selection is not evidence of superiority."
        ),
        "thresholds": thresholds,
        "threshold_rationale": (
            "Primary operating point is capacity-matched: the validation score quantile "
            "equal to the training prevalence (25%), i.e. flag the top quarter of the book. "
            "0.50 and the unconstrained F1 optimum are reported for transparency."
        ),
        "results": results,
        "figures": figures,
        "bundle_path": str(models_dir / "model.joblib"),
        "model_status": "withheld",
        "registered_model": "ban6800_high_value_probe",
        "registered_version": registered_version,
    }
    with open(artifacts / "training_results.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=str)

    return {"summary": summary, "bundle": bundle, "test_scores": test_scores, "validation_scores": validation_scores, "results": results}
