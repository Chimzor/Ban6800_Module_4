"""Contract tests: the model must not see the label, its encodings, or row IDs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.config import load_settings
from src.data import FEATURE_REGISTER, build_dataset

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def settings():
    return load_settings()


@pytest.fixture(scope="module")
def dataset(settings):
    return build_dataset(settings)


def test_target_is_never_a_feature(settings):
    assert settings.target not in settings.features


@pytest.mark.parametrize(
    "column",
    ["balance", "balance_band", "is_minor", "marketing_eligible", "balance_imputed", "balance_outlier", "churn_label", "high_value_flag"],
)
def test_leakage_columns_are_excluded(column):
    role = FEATURE_REGISTER[column][0]
    assert role in {"leakage", "target", "excluded"}
    assert column not in ["gender", "region", "job_classification", "age", "tenure_days"]


def test_feature_register_covers_every_gold_column(dataset):
    assert set(FEATURE_REGISTER).issuperset(set(dataset.frame.columns))


def test_splits_are_disjoint(dataset):
    train = set(dataset.X_train.index)
    validation = set(dataset.X_val.index)
    test = set(dataset.X_test.index)
    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)
    assert len(train) + len(validation) + len(test) == len(dataset.frame)


def test_split_preserves_prevalence(dataset):
    overall = dataset.y.mean()
    for split in (dataset.y_train, dataset.y_val, dataset.y_test):
        assert abs(split.mean() - overall) < 0.01


def test_churn_label_is_absent(dataset):
    """The business target must still be reported as unlabelled, not silently filled."""
    assert dataset.audit["churn_label_non_null"] == 0


def test_small_groups_are_flagged(dataset):
    underpowered = dataset.audit["protected_groups_below_min_size"]
    assert "Northern Ireland" in underpowered["region"]
    assert "55-64" in underpowered["age_band"]


def test_no_null_features(dataset):
    assert not dataset.X.isna().any().any()


def test_fairness_report_covers_all_protected_attributes():
    report = json.loads((ROOT / "artifacts" / "fairness_report.json").read_text())
    assert set(report["attributes"]) == {"gender", "age_band", "region"}
    for attribute in report["attributes"].values():
        assert "demographic_parity_difference" in attribute
        assert "equalized_odds_difference" in attribute
