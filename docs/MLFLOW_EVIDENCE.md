# MLflow evidence

**Tracking URI:** `sqlite:///mlruns/mlflow.db`

**Experiment:** `BAN6800-M4-validation`

**Registered model:** `ban6800_high_value_probe`, version 1, alias `withheld`.

## Runs

| Run | Test AUC | CV AUC | Test PR-AUC | Brier | Accuracy | Selection rate | Permutation p | Status |
|---|---|---|---|---|---|---|---|---|
| naive-with-balance-LEAKAGE | 0.9999 | — | — | — | — | — | — | FINISHED |
| gradient_boosting-honest | 0.5155 | 0.4924 | 0.2771 | 0.1888 | 0.6395 | 0.2416 | 0.2557 | FINISHED |
| random_forest-honest | 0.5375 | 0.4919 | 0.2597 | 0.2181 | 0.6395 | 0.2313 | 0.0569 | FINISHED |
| logistic_regression-honest | 0.5289 | 0.4736 | 0.2730 | 0.2496 | 0.6382 | 0.2584 | 0.1109 | FINISHED |

The `naive-with-balance-LEAKAGE` run is retained deliberately. It shows what the headline metric would have been if balance had been left in the feature set.

To browse: `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5001` from the project root.

Figure: `fig16_mlflow_runs.png`.
