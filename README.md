# BAN6800 Module 4 — Model Validation Pack

**Okonkwo Jude Samson · Nexford University · November 2026**

A predictive model development and validation pack that answers a question most
submissions avoid: *does the data support the model the business asked for?*

For this project, it does not. The pack proves that with the same rigour it would
have applied to a model that worked — three tuned algorithms, MLflow tracking,
SHAP, LIME, counterfactuals, Fairlearn fairness metrics, mitigation, sensitivity
analysis, a Model Card and a FastAPI service — and then withholds the model.

---

## Headline result

| Measure | Value |
|---|---|
| `churn_label` populated | **0 of 5,155 rows** |
| Executed target (probe) | `high_value_flag`, 25.0% prevalence |
| Test ROC-AUC, selected model | **0.515** (95% CI 0.471–0.562) |
| Permutation test, H0: AUC = 0.5 | **p = 0.256** |
| Naive model with `balance` included | AUC **0.9999** (leakage demonstration) |
| Region disparate impact ratio | **0.25** (breaches the 0.80 floor) |
| Max decision-flip rate under perturbation | **34%** |
| PSI, train vs test | 0.019 |
| Unit and contract tests | **37 passing** |
| Release decision | **Withheld** |

The region result matters: a model with *no* signal still fails a four-fifths
audit once the operating threshold is capacity-constrained. Fairness is a
property of the decision rule, not only of the model.

---

## What is in this folder

| Path | Contents |
|---|---|
| `config/model_config.yaml` | Target definitions, split, tuning and fairness thresholds |
| `src/data.py` | Feature register, leakage controls, splits, provenance audit |
| `src/train.py` | Three algorithms, randomised search, MLflow logging, registry |
| `src/evaluate.py` | AUC with bootstrap CIs, permutation test, ROC/PR, calibration |
| `src/xai.py` | SHAP global/local, LIME, DiCE + exhaustive counterfactual grid |
| `src/fairness.py` | Fairlearn metrics, bootstrap intervals, ThresholdOptimizer |
| `src/sensitivity.py` | Perturbation tests, decision flips, PSI |
| `src/model_card.py` | Model Card generated from measured artefacts |
| `src/run_all.py` | End-to-end orchestration |
| `app/main.py` | FastAPI `/predict`, `/health`, `/model-card`, `/metrics` |
| `notebooks/01_shap_analysis.ipynb` | Executed SHAP analysis notebook |
| `artifacts/` | Metrics, fairness report, XAI report, sensitivity, 15 figures |
| `docs/MODEL_CARD.md` | Model Card (withheld) |
| `models/model.joblib` | Serialized pipeline |
| `mlruns/mlflow.db` | MLflow tracking store and model registry |
| `tests/` | 37 contract, API and evidence tests |

---

## Run it

```bash
python -m pip install -r requirements.txt

# Rebuild everything: data audit, training, MLflow, XAI, fairness, sensitivity
MLFLOW_DISABLE_AGENT_HINT=1 python -m src.run_all

# Tests
python -m pytest

# API
uvicorn app.main:app --reload --port 8000

# MLflow UI
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5001
```

`make run`, `make test`, `make api` and `make mlflow` wrap the same commands.

---

## Why the model is withheld

1. **No business label.** `churn_label` is null in every row. Module 3 documented
   the missing core-banking closure feed; Module 4 confirms it never arrived.
2. **No learnable proxy.** The only observed binary outcome, `high_value_flag`,
   is a quantile of `balance`. Balance is statistically independent of every
   candidate predictor: age r = −0.001 (p = 0.96), tenure r = −0.018 (p = 0.21),
   and Kruskal–Wallis p > 0.2 across gender, region and job class.
3. **The apparent signal is leakage.** Adding `balance` back produces AUC 0.9999,
   because the label is defined from it. That experiment is logged as
   `naive-with-balance-LEAKAGE` and excluded from release.
4. **Counterfactuals contradict each other.** The same customer crosses the
   threshold by *increasing* tenure from 84 to 150 days and by *decreasing* it
   to 60 days. No coherent recourse exists.
5. **Fairness fails anyway.** At the capacity-matched threshold, the region
   disparate impact ratio is 0.25. Mitigation (ThresholdOptimizer) lifts it to
   0.92 while cutting accuracy from 0.64 to 0.51 — a bad trade for a model with
   no signal.

---

## Provenance and honest limitations

- **Synthetic augmentation.** Module 3 added 1,141 rows by sampling each column
  independently from its marginal. Independent sampling destroys the joint
  distribution, so those rows cannot carry real inter-feature structure. The
  rows are not flagged in the gold table and cannot be separated post hoc.
- **Single snapshot.** All records are 2015 joiners observed at 2015-12-31.
  There is no behavioural history, no product holding and no closure record.
- **Small groups.** Northern Ireland has 52 test rows and 16–24 has 51; both are
  reported as underpowered rather than as passing.
- **Metrics are properties of the extract, not of customers.** No claim in this
  pack should be read as evidence about real UK bank customers.

---

## Mapping to the Module 4 technical requirements

| Requirement | Where |
|---|---|
| Experiment tracking | `mlruns/mlflow.db`, `artifacts/mlflow_runs.csv` |
| Model registry with version and stage | MLflow alias `withheld`, version 1 |
| Model serialization | `models/model.joblib` |
| `/predict` endpoint | `app/main.py` |
| XAI global | `artifacts/figures/fig7_shap_summary.png`, `fig8` |
| XAI local | `fig11_shap_waterfall_*.png`, `fig12_lime_*.png` |
| Counterfactuals | `artifacts/counterfactuals.json`, notebook section 4 |
| Fairness metrics | `artifacts/fairness_report.json`, `fig13`, `fig14` |
| Bias mitigation | `fairness_report.json` → `mitigation` |
| Model Card | `docs/MODEL_CARD.md` |
| Sensitivity analysis | `artifacts/sensitivity_report.json`, `fig15` |
| SHAP notebook | `notebooks/01_shap_analysis.ipynb` |
