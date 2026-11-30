"""Evidence tests: the report's claims must be reproducible from the artefacts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def load(name: str) -> dict:
    return json.loads((ARTIFACTS / name).read_text())


def test_test_auc_is_at_chance():
    training = load("training_results.json")
    best = training["best_model"]
    auc = training["results"][best]["test"]["roc_auc"]
    interval = training["results"][best]["auc"]
    assert auc < 0.60
    assert interval["ci_lower"] <= 0.5 <= interval["ci_upper"]


def test_permutation_test_does_not_reject_chance():
    training = load("training_results.json")
    for name in ("logistic_regression", "random_forest", "gradient_boosting"):
        assert training["results"][name]["permutation"]["p_value_one_sided"] > 0.01


def test_leakage_demonstration_is_near_perfect():
    training = load("training_results.json")
    assert training["results"]["naive_leakage"]["auc"] > 0.99


def test_shap_values_are_additive():
    xai = load("xai_report.json")
    assert xai["global"]["additivity_max_error"] < 1e-6


def test_region_breaches_the_four_fifths_rule():
    fairness = load("fairness_report.json")
    assert fairness["attributes"]["region"]["disparate_impact_ratio_min_max"] < 0.80


def test_gender_is_within_the_module_1_band():
    fairness = load("fairness_report.json")
    ratio = fairness["attributes"]["gender"]["disparate_impact_ratio_min_max"]
    assert 0.80 <= ratio <= 1.25


def test_small_groups_are_reported_as_underpowered():
    fairness = load("fairness_report.json")
    assert "Northern Ireland" in fairness["attributes"]["region"]["underpowered_groups"]


def test_psi_is_low_but_decisions_are_not_stable():
    sensitivity = load("sensitivity_report.json")
    assert sensitivity["psi_train_vs_test"] < 0.25
    assert sensitivity["max_decision_flip_rate"] > 0.05


def test_model_card_withholds_approval():
    card = (ROOT / "docs" / "MODEL_CARD.md").read_text()
    assert "WITHHELD" in card
    assert "Do not deploy" in card


def test_counterfactual_analysis_is_present():
    xai = load("xai_report.json")
    counterfactuals = xai["counterfactuals"]
    assert counterfactuals["available"] is True
    assert "verdict" in counterfactuals
    assert counterfactuals["grid"]["tested_combinations"] > 0
