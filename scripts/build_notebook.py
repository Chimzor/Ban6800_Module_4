"""Build and execute the SHAP analysis notebook.

Run from the project root:  python scripts/build_notebook.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "01_shap_analysis.ipynb"

cells: list[tuple[str, str]] = []

cells.append(("markdown", """# SHAP analysis — BAN6800 Module 4 high-value probe

**Question.** Can the Module 3 gold table separate customers on an observed outcome?

**What is explained here.** The target is `high_value_flag` (balance at or above the 75th percentile). It is a *probe*, not the business target: `churn_label` is null in every row, so a churn model cannot be fitted. The probe tests the necessary condition that the feature set carries information about a customer outcome at all.

**Reading rule.** SHAP is faithful to the model. A faithful explanation of a model that cannot beat chance is still an explanation of noise. The additivity check confirms the arithmetic; the refit stability and the AUC confirm what the arithmetic is worth."""))

cells.append(("code", """%matplotlib inline
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

root = Path.cwd()
if not (root / "src").exists():
    root = root.parent
sys.path.insert(0, str(root))
from src.config import load_settings
from src.data import build_dataset

settings = load_settings()
dataset = build_dataset(settings)
bundle = joblib.load(settings.path("models", "model.joblib"))

X_test = dataset.X_test
matrix = np.asarray(bundle["preprocessor"].transform(X_test), dtype=float)
names = bundle["feature_names"]
proba = bundle["pipeline"].predict_proba(X_test)[:, 1]

print(f"rows={len(dataset.frame):,}  features={len(settings.features)}  target={settings.target}")
print(f"churn_label populated: {dataset.audit['churn_label_non_null']} of {dataset.audit['rows']:,}")
print(f"test rows={len(X_test):,}  positive rate={dataset.y_test.mean():.3f}")
print(f"test AUC={json.load(open(settings.path('artifacts','training_results.json')))['results'][bundle['model_name']]['test']['roc_auc']:.4f}")"""))

cells.append(("markdown", """## 1. Global explanation

The beeswarm orders features by mean absolute SHAP value. Colour is the feature value: red high, blue low."""))

cells.append(("code", """explainer = shap.TreeExplainer(bundle["estimator"])
raw = explainer.shap_values(matrix)
values = raw[1] if isinstance(raw, list) else np.asarray(raw)
if values.ndim == 3:
    values = values[..., 1]
base = explainer.expected_value
base = float(np.ravel(np.asarray(base, dtype=float))[-1])

plt.figure(figsize=(8.5, 5))
shap.summary_plot(values, matrix, feature_names=names, max_display=12, show=False)
plt.title("SHAP summary — high-value probe", loc="left", fontweight="bold")
plt.tight_layout()
plt.show()"""))

cells.append(("markdown", """### Additivity check

SHAP values plus the base value must reconstruct the model's raw output. For a log-loss classifier that is the log-odds, not the probability."""))

cells.append(("code", """clipped = np.clip(proba, 1e-6, 1 - 1e-6)
logit = np.log(clipped / (1 - clipped))
error = np.abs(values.sum(axis=1) + base - logit)
print(f"max additivity error: {error.max():.2e}")
print(f"mean |SHAP| by feature:")
for i in np.argsort(np.abs(values).mean(axis=0))[::-1][:8]:
    print(f"  {names[i]:40s} {np.abs(values[:, i]).mean():.4f}")"""))

cells.append(("markdown", """## 2. Local explanation — one customer

The waterfall shows how each feature moves this customer away from the base value."""))

cells.append(("code", """median_row = int(np.argmin(np.abs(proba - np.median(proba))))
explanation = shap.Explanation(
    values=values[median_row],
    base_values=base,
    data=matrix[median_row],
    feature_names=names,
)
print(f"row={median_row}  score={proba[median_row]:.3f}  actual={int(dataset.y_test.iloc[median_row])}")
shap.plots.waterfall(explanation, max_display=8, show=False)
plt.tight_layout()
plt.show()"""))

cells.append(("markdown", """## 3. LIME on the same customer

LIME fits a local surrogate. If SHAP and LIME agree, the explanation is at least locally robust to method choice; if they disagree, the disagreement is evidence about the model, not about the customer."""))

cells.append(("code", """lime_explainer = LimeTabularExplainer(
    matrix,
    feature_names=names,
    class_names=["not high-value", "high-value"],
    mode="classification",
    discretize_continuous=False,
    random_state=settings.seed,
)
lime_exp = lime_explainer.explain_instance(
    matrix[median_row],
    lambda x: bundle["estimator"].predict_proba(x),
    num_features=8,
    num_samples=4000,
)
lime_pairs = lime_exp.as_list()
pd.DataFrame(lime_pairs, columns=["feature", "LIME weight"])"""))

cells.append(("markdown", """## 4. Counterfactuals — what would need to change?

DiCE's random search returns nothing on a flat score surface, so the pack also runs an exhaustive one- and two-feature grid over values observed in training."""))

cells.append(("code", """cf = json.load(open(settings.path("artifacts", "counterfactuals.json")))
print("verdict:", cf["verdict"])
print("DiCE regimes:", {k: v.get("found", 0) for k, v in cf["regimes"].items()})
print("grid tested:", cf["grid"]["tested_combinations"], "found:", cf["grid"]["found"])
rows = []
for example in cf["grid"]["minimal_examples"]:
    for feature, change in example["changes"].items():
        rows.append({"feature": feature, "from": change["from"], "to": change["to"], "score": round(example["score"], 3)})
pd.DataFrame(rows).head(10)"""))

cells.append(("markdown", """The same customer crosses the threshold by moving tenure **up** (84 → 150 days) and by moving it **down** (84 → 60 days). A decision rule that points in both directions is not a rule. This is the clearest single piece of evidence that the model is fitting noise."""))

cells.append(("markdown", """## 5. Stability and the release decision"""))

cells.append(("code", """xai = json.load(open(settings.path("artifacts", "xai_report.json")))
fairness = json.load(open(settings.path("artifacts", "fairness_report.json")))
print("refit rank correlation:", round(xai["global"]["rank_stability_spearman_mean"], 3),
      "(min", round(xai["global"]["rank_stability_spearman_min"], 3), ")")
print("SHAP/LIME rank agreement:", [round(v, 2) for v in xai["local"]["shap_lime_rank_agreement"]])
print()
print("Fairness at the operating threshold:")
for attribute, block in fairness["attributes"].items():
    print(f"  {attribute:10s} DP diff={block['demographic_parity_difference']:.3f}  "
          f"DI ratio={block['disparate_impact_ratio_min_max']:.3f}  "
          f"EO diff={block['equalized_odds_difference']:.3f}")"""))

cells.append(("markdown", """## Conclusion

1. The SHAP arithmetic is exact, and the explanations are stable enough to describe the model (refit rank correlation ≈ 0.75).
2. The model they describe has no discrimination (test AUC 0.515, 95% CI 0.471–0.562, permutation p = 0.256).
3. Counterfactuals are contradictory, so there is no coherent recourse to offer a customer.
4. Region breaches the four-fifths rule at the capacity-matched threshold even though the model has no signal. A flat model plus a capacity cut-off is still a distributive decision.

**Therefore:** the explanations are publishable as validation evidence and must not be published as customer insight. The model is withheld."""))

notebook = nbformat.v4.new_notebook()
notebook["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
for kind, source in cells:
    if kind == "markdown":
        notebook.cells.append(nbformat.v4.new_markdown_cell(source))
    else:
        notebook.cells.append(nbformat.v4.new_code_cell(source))

client = NotebookClient(notebook, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
client.execute()

OUT.parent.mkdir(parents=True, exist_ok=True)
nbformat.write(notebook, OUT)
print(f"wrote {OUT} with {len(notebook.cells)} cells")
