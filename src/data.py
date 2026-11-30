"""Data contracts, feature register, splitting and provenance audits.

Every column in the Module 3 gold table is classified here. The register is the
single source of truth for what the model is allowed to see, and it is exported
to ``artifacts/feature_register.json`` so the report and the API cannot drift
away from the code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# name -> (role, reason)
FEATURE_REGISTER: dict[str, tuple[str, str]] = {
    "customer_key": ("identifier", "Pseudonymous key; no predictive meaning and a leakage vector if the same key is used for grouping."),
    "crm_ref": ("identifier", "Surrogate CRM reference; row identifier only."),
    "gender": ("feature", "Protected attribute, retained as a feature exactly as Module 2 planned, and also audited for fairness."),
    "age": ("feature", "Protected attribute, retained as numeric feature; capped at 100 by Module 3 quality gate."),
    "age_band": ("fairness_only", "Derived from age; kept for slicing, never fed to the model (Module 3 governance note)."),
    "region": ("feature", "Geography; also a fairness slice. Strongly coupled to age in this extract."),
    "region_code": ("excluded", "Deterministic recode of region; adds no information and invites false importance."),
    "job_classification": ("feature", "Socio-economic proxy; the variable Module 1 wanted to use for tailored credit products."),
    "date_joined": ("excluded", "Temporal identifier; replaced by tenure_days so the model cannot memorise calendar dates."),
    "tenure_days": ("feature", "snapshot_date - date_joined, floored at 0 (Module 3 TR-01)."),
    "tenure_months": ("excluded", "Deterministic rescaling of tenure_days (TR-02); collinear duplicate."),
    "balance": ("leakage", "The target is a quantile of balance; including it returns AUC 1.000. Excluded after the leakage experiment."),
    "balance_band": ("leakage", "Deterministic function of balance (TR-04); a second encoding of the label."),
    "is_minor": ("excluded", "Deterministic function of age (CQ-11); would let the model recover age exactly."),
    "marketing_eligible": ("excluded", "Deterministic function of is_minor (TR-06); label-adjacent governance flag."),
    "high_value_flag": ("target", "Executed target (TR-05). Never a feature."),
    "churn_label": ("target", "Business target; 100% null in the extract, so it cannot be fitted."),
    "snapshot_date": ("excluded", "Constant 2015-12-31 across every row."),
    "age_imputed": ("excluded", "Quality flag derived from the age repair path; correlates with age missingness, not with the outcome."),
    "balance_imputed": ("leakage", "Balance-derived repair flag; encodes information about the excluded outcome variable."),
    "balance_outlier": ("leakage", "Balance-derived IQR flag; a coarse encoding of the outcome."),
    "region_population_share": ("excluded", "External ONS constant per region; a duplicate of region with a different scale."),
    "min_group_size_ok": ("excluded", "Constant True after the Module 3 small-group gate."),
    "recommended_product_family": ("excluded", "Output of the Module 3 rules engine (IN-03); a post-decision artefact, not an input."),
    "human_approval_required": ("excluded", "Constant True governance flag."),
}

PROVENANCE_NOTES = {
    "source": "P6 UK Bank Customer Profile Data (Module 3 raw extract, 4,014 rows x 9 fields).",
    "augmentation": (
        "Module 3 added 1,141 rows by sampling each column independently from its "
        "empirical marginal, then injecting bounded noise (augmentation.py, seed 42). "
        "Independent marginal sampling destroys the joint distribution, so the "
        "augmented block cannot carry real inter-feature structure."
    ),
    "identifiability": (
        "Synthetic rows are not flagged in the gold table; only the ingestion-time "
        "ID block separated them. They cannot be removed post hoc."
    ),
    "label": "churn_label is nullable by design and contains no values.",
}


@dataclass
class Dataset:
    frame: pd.DataFrame
    X: pd.DataFrame
    y: pd.Series
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    audit: dict[str, Any]


def load_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"gender", "age", "region", "job_classification", "tenure_days", "high_value_flag", "churn_label"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"gold table is missing required columns: {sorted(missing)}")
    return frame


def build_design_matrix(frame: pd.DataFrame, features: list[str], target: str) -> tuple[pd.DataFrame, pd.Series]:
    X = frame[features].copy()
    y = frame[target].astype(int)
    if X.isna().any().any():
        raise ValueError("feature matrix contains nulls; Module 3 guarantees a complete gold table")
    return X, y


def make_splits(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    test_size: float,
    validation_size: float,
    seed: int,
    stratify: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    strat = y if stratify else None
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=strat
    )
    relative_val = validation_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=relative_val,
        random_state=seed,
        stratify=y_train_full if stratify else None,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def _near_duplicate_audit(X_train: pd.DataFrame, X_test: pd.DataFrame, categorical: list[str]) -> dict[str, Any]:
    """Nearest-neighbour distance in one-hot space.

    Module 3's augmentation sampled columns independently and added bounded noise
    to numeric fields. Exact clones were cleaned out, but near-clones can still
    straddle the split and inflate test performance. This audit quantifies it.
    """
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import OneHotEncoder

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    combined = pd.concat([X_train, X_test], axis=0)
    encoded = encoder.fit_transform(combined[categorical])
    numeric = combined.drop(columns=categorical).to_numpy(dtype=float)
    numeric = (numeric - numeric.mean(axis=0)) / (numeric.std(axis=0) + 1e-9)
    matrix = np.hstack([encoded, numeric])
    train_matrix = matrix[: len(X_train)]
    test_matrix = matrix[len(X_train) :]

    neighbours = NearestNeighbors(n_neighbors=1).fit(train_matrix)
    distances, _ = neighbours.kneighbors(test_matrix)
    distances = distances.ravel()
    exact_clones = int((distances < 1e-9).sum())
    return {
        "test_rows": int(len(distances)),
        "distance_min": float(distances.min()),
        "distance_median": float(np.median(distances)),
        "distance_p05": float(np.quantile(distances, 0.05)),
        "exact_clone_count": exact_clones,
        "fraction_below_0_05": float((distances < 0.05).mean()),
        "note": (
            f"{exact_clones} test rows ({exact_clones / len(distances):.1%}) have an exact "
            f"feature-space clone in training, and {(distances < 0.05).mean():.1%} have a "
            "neighbour within 0.05. The split is therefore not fully independent. That "
            "biases performance upward, which makes the observed chance-level AUC a "
            "conservative result rather than an optimistic one."
        ),
    }


def build_dataset(settings) -> Dataset:
    frame = load_frame(settings.data_path)
    X, y = build_design_matrix(frame, settings.features, settings.target)
    X_train, X_val, X_test, y_train, y_val, y_test = make_splits(
        X,
        y,
        test_size=float(settings.raw["split"]["test_size"]),
        validation_size=float(settings.raw["split"]["validation_size"]),
        seed=settings.seed,
        stratify=bool(settings.raw["split"]["stratify"]),
    )

    protected_present = [c for c in settings.protected if c in frame.columns]
    group_counts = {
        column: {str(k): int(v) for k, v in frame[column].value_counts().sort_index().items()}
        for column in protected_present
    }
    # A group can be large in the population and still be too small to audit in
    # the test split. Power is a property of the evaluation sample, so the
    # underpowered flag is computed on the test rows only.
    test_frame = frame.loc[X_test.index]
    small_groups = {
        column: {str(k): int(v) for k, v in test_frame[column].value_counts().items() if v < int(settings.raw["fairness"]["min_group_size"])}
        for column in protected_present
    }

    audit = {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "target": settings.target,
        "target_prevalence": float(y.mean()),
        "target_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "churn_label_non_null": int(frame["churn_label"].notna().sum()) if "churn_label" in frame else 0,
        "class_balance_split": {
            "train": float(y_train.mean()),
            "validation": float(y_val.mean()),
            "test": float(y_test.mean()),
        },
        "split_sizes": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "protected_group_counts": group_counts,
        "protected_groups_below_min_size": small_groups,
        "feature_register": {k: {"role": v[0], "reason": v[1]} for k, v in FEATURE_REGISTER.items()},
        "features_used": settings.features,
        "provenance": PROVENANCE_NOTES,
        "near_duplicates": _near_duplicate_audit(X_train, X_test, settings.categorical),
    }

    return Dataset(
        frame=frame,
        X=X,
        y=y,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        audit=audit,
    )


def write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
