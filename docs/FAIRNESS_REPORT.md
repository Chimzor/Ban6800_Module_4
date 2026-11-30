# Fairness Metrics Report — BAN6800 Module 4

**Model:** gradient-boosting high-value probe, version 0.1.0 — **withheld**.

**Operating threshold:** 0.285 (capacity-matched: top 25% of the validation score distribution).

**Evaluation set:** 774 held-out test rows. Selection rates carry 95% bootstrap intervals.

## Summary

| Attribute | Demographic parity difference | DP ratio | Equalized odds difference | DI min/max | Breach (0.80–1.25) |
|---|---|---|---|---|---|
| gender | 0.033 | 0.871 | 0.130 | 0.871 | No |
| age_band | 0.069 | 0.766 | 0.161 | 0.766 | Yes |
| region | 0.289 | 0.250 | 0.493 | 0.250 | Yes |

## Gender

Reference group: **Male**. Underpowered groups (<100 test rows): none.

| Group | n | Selection rate | 95% CI | TPR | FPR | Prevalence | DI vs reference |
|---|---|---|---|---|---|---|---|
| Female | 366 | 0.224 | 0.186–0.268 | 0.337 | 0.191 | 0.227 | 0.871 |
| Male | 408 | 0.257 | 0.216–0.302 | 0.207 | 0.276 | 0.272 | 1.000 |

## Age Band

Reference group: **35-44**. Underpowered groups (<100 test rows): 16-24, 55-64.

| Group | n | Selection rate | 95% CI | TPR | FPR | Prevalence | DI vs reference |
|---|---|---|---|---|---|---|---|
| 16-24 | 51 | 0.294 | 0.176–0.431 | 0.222 | 0.333 | 0.353 | 1.228 |
| 25-34 | 232 | 0.246 | 0.194–0.306 | 0.361 | 0.205 | 0.263 | 1.025 |
| 35-44 | 288 | 0.240 | 0.194–0.288 | 0.200 | 0.251 | 0.226 | 1.000 |
| 45-54 | 142 | 0.225 | 0.162–0.296 | 0.235 | 0.222 | 0.239 | 0.941 |
| 55-64 | 61 | 0.230 | 0.115–0.328 | 0.250 | 0.222 | 0.262 | 0.958 |

## Region

Reference group: **England**. Underpowered groups (<100 test rows): Northern Ireland.

| Group | n | Selection rate | 95% CI | TPR | FPR | Prevalence | DI vs reference |
|---|---|---|---|---|---|---|---|
| England | 405 | 0.198 | 0.160–0.237 | 0.220 | 0.191 | 0.225 | 1.000 |
| Northern Ireland | 52 | 0.096 | 0.019–0.192 | 0.062 | 0.111 | 0.308 | 0.487 |
| Scotland | 208 | 0.288 | 0.231–0.351 | 0.250 | 0.304 | 0.288 | 1.460 |
| Wales | 109 | 0.385 | 0.294–0.486 | 0.556 | 0.329 | 0.248 | 1.951 |

## Mitigation

`ThresholdOptimizer` (demographic parity, balanced accuracy) was fitted on the training split and applied to test.

| Attribute | Accuracy before | Accuracy after | DP difference before | DP difference after | EO difference before | EO difference after |
|---|---|---|---|---|---|---|
| gender | 0.640 | 0.497 | 0.033 | 0.047 | 0.130 | 0.055 |
| age_band | 0.640 | 0.537 | 0.069 | 0.162 | 0.161 | 0.216 |
| region | 0.640 | 0.508 | 0.289 | 0.077 | 0.493 | 0.255 |

## Interpretation

Gender is inside the Module 1 band. Age band fails narrowly, and both extreme groups are underpowered. Region fails decisively: Northern Ireland is selected at 9.6% and Wales at 38.5% at the same threshold.

The breach is not evidence that region predicts high-value status. It is evidence that a capacity-constrained cut-off amplifies small, noise-driven score differences into a distributive decision. Mitigation reduces the region gap but costs roughly 13 accuracy points and does not fix equalized odds. For a model with no signal, the defensible action is to withhold it rather than to post-process it.

Figures: `fig13_fairness_selection.png`, `fig14_fairness_impact.png`.
