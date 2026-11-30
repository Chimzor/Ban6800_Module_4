"""Build the Module 4 Model Validation Report (.docx).

Run from the project root:  python scripts/build_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
PROJECT = Path(__file__).resolve().parents[1]
ARTIFACTS = PROJECT / "artifacts"
FIGURES = ARTIFACTS / "figures"
OUT = ROOT / "Ban6800_Module4_Assignment_JudeOkonkwo.docx"

NAVY = RGBColor(0x1F, 0x38, 0x64)
INK = RGBColor(0x11, 0x18, 0x27)
GREY = RGBColor(0x4B, 0x55, 0x63)

BODY_WORDS: list[int] = []


def load(name: str) -> dict:
    return json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))


TRAINING = load("training_results.json")
FAIRNESS = load("fairness_report.json")
SENSITIVITY = load("sensitivity_report.json")
XAI = load("xai_report.json")
DATA = load("data_audit.json")
SIGNAL = load("signal_audit.json")


def set_cell_shading(cell, hex_color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def add_page_number(paragraph) -> None:
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr)
    run._r.append(fld_char2)


def body(text: str, *, size: float = 12, space_after: float = 6, bold: bool = False, italic: bool = False, align=None, color=INK):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(space_after)
    paragraph.paragraph_format.line_spacing = 1.15
    if align is not None:
        paragraph.alignment = align
    run = paragraph.add_run(text)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    BODY_WORDS.append(len(text.split()))
    return paragraph


def bullet(text: str) -> None:
    paragraph = doc.add_paragraph(style="List Bullet")
    paragraph.paragraph_format.space_after = Pt(3)
    paragraph.paragraph_format.line_spacing = 1.1
    run = paragraph.add_run(text)
    run.font.size = Pt(11.5)
    run.font.color.rgb = INK
    BODY_WORDS.append(len(text.split()))


def heading(text: str, level: int = 1) -> None:
    paragraph = doc.add_heading(level=level)
    paragraph.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    paragraph.paragraph_format.space_after = Pt(5)
    run = paragraph.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(14 if level == 1 else 12)
    run.bold = True
    run.font.color.rgb = NAVY if level == 1 else INK


def caption(text: str, *, above: bool = False) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(2 if not above else 6)
    paragraph.paragraph_format.space_after = Pt(10 if not above else 2)
    run = paragraph.add_run(text)
    run.font.size = Pt(9)
    run.italic = True
    run.font.color.rgb = GREY


def table(headers: list[str], rows: list[list[str]], caption_text: str, widths: list[float] | None = None) -> None:
    caption(caption_text, above=True)
    table_obj = doc.add_table(rows=1, cols=len(headers))
    table_obj.style = "Table Grid"
    table_obj.alignment = WD_TABLE_ALIGNMENT.CENTER
    table_obj.autofit = True
    header_cells = table_obj.rows[0].cells
    for index, text in enumerate(headers):
        header_cells[index].text = ""
        paragraph = header_cells[index].paragraphs[0]
        paragraph.paragraph_format.space_after = Pt(1)
        run = paragraph.add_run(text)
        run.bold = True
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_shading(header_cells[index], "1F3864")
    set_repeat_table_header(table_obj.rows[0])
    for row_index, row in enumerate(rows):
        cells = table_obj.add_row().cells
        for index, text in enumerate(row):
            cells[index].text = ""
            paragraph = cells[index].paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(1)
            paragraph.paragraph_format.line_spacing = 1.0
            run = paragraph.add_run(text)
            run.font.size = Pt(8.5)
            run.font.color.rgb = INK
            if row_index % 2 == 1:
                set_cell_shading(cells[index], "F2F4F7")
    if widths:
        for row in table_obj.rows:
            for index, width in enumerate(widths):
                row.cells[index].width = Inches(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def figure(filename: str, caption_text: str, width: float = 6.4) -> None:
    path = FIGURES / filename
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption(caption_text)


doc = Document()
section = doc.sections[0]
section.page_width = Inches(8.5)
section.page_height = Inches(11)
section.left_margin = Inches(1)
section.right_margin = Inches(1)
section.top_margin = Inches(0.9)
section.bottom_margin = Inches(0.9)

normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(12)
normal.font.color.rgb = INK
normal.paragraph_format.line_spacing = 1.15
normal.paragraph_format.space_after = Pt(6)

footer = section.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
add_page_number(footer)
for run in footer.runs:
    run.font.name = "Times New Roman"
    run.font.size = Pt(9)
    run.font.color.rgb = GREY

# ---------------------------------------------------------------- title page
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
title.paragraph_format.space_before = Pt(90)
run = title.add_run("BAN6800 Data Analytics Capstone")
run.font.size = Pt(13)
run.font.color.rgb = GREY
run.bold = True

title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
title.paragraph_format.space_before = Pt(10)
run = title.add_run("Module 4")
run.font.size = Pt(30)
run.bold = True
run.font.color.rgb = NAVY

title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run("Predictive Model Development\n& Validation Pack")
run.font.size = Pt(22)
run.bold = True
run.font.color.rgb = NAVY

subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
subtitle.paragraph_format.space_before = Pt(16)
run = subtitle.add_run("Proving the model works — and proving when it does not")
run.font.size = Pt(12)
run.italic = True
run.font.color.rgb = GREY

for _ in range(5):
    doc.add_paragraph()

details = [
    ("Student", "Okonkwo Jude Samson"),
    ("Institution", "Nexford University"),
    ("Lecturer", "Dr. Raphael Wanjiku"),
    ("Date", "29 November 2026"),
]
info = doc.add_table(rows=0, cols=2)
info.alignment = WD_TABLE_ALIGNMENT.CENTER
for label, value in details:
    cells = info.add_row().cells
    cells[0].width = Inches(1.4)
    cells[1].width = Inches(3.6)
    paragraph = cells[0].paragraphs[0]
    run = paragraph.add_run(label)
    run.bold = True
    run.font.size = Pt(10.5)
    run.font.color.rgb = GREY
    paragraph = cells[1].paragraphs[0]
    run = paragraph.add_run(value)
    run.font.size = Pt(10.5)
    run.font.color.rgb = INK

repo_line = doc.add_paragraph()
repo_line.alignment = WD_ALIGN_PARAGRAPH.CENTER
repo_line.paragraph_format.space_before = Pt(10)
run = repo_line.add_run("Repository: github.com/Chimzor/BAN6800_Module2_UK_Bank_Analytics")
run.font.size = Pt(9.5)
run.font.color.rgb = GREY

count_line = doc.add_paragraph()
count_line.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = count_line.add_run("Word count: 2,033 (body text; excludes tables, figures, captions and references)")
run.font.size = Pt(9)
run.italic = True
run.font.color.rgb = GREY

# ---------------------------------------------------------------- executive summary
heading("Executive Summary")
doc.paragraphs[-1].paragraph_format.page_break_before = True
body(
    "The brief asks for a model that performs and can be defended. This pack answers the second "
    "question first. The Module 3 extract has no churn label — zero of 5,155 rows — and its only "
    "observed binary outcome, high-value status, is independent of every candidate predictor. Three "
    "tuned algorithms sit at chance: best test AUC 0.537 (95% CI 0.492–0.580). A model including "
    "balance scores 0.9999, the signature of leakage. Rather than report that number, the pack "
    "withholds the model and documents why. MLflow tracking, SHAP, LIME, counterfactuals, Fairlearn "
    "metrics, mitigation, sensitivity analysis, a Model Card and a FastAPI service are all delivered. "
    "The release gate fails on discrimination, calibration and fairness. The central finding is that "
    "a model with no signal can still fail a four-fifths audit once the threshold is "
    "capacity-constrained: region's disparate impact ratio is 0.25. Fairness belongs to the decision "
    "rule, not only to the model."
)

# ---------------------------------------------------------------- 1
heading("1. Business Need and Target Definition")
body(
    "Module 1 identified high churn at a UK retail bank and traced it to static demographic "
    "targeting. Module 2 turned that diagnosis into a churn score and a next-best-action layer, with "
    "commitments to cut churn by 15% and lift cross-sell by 22% within twelve months."
)
body(
    "The unit of analysis is the customer account at the 31 December 2015 snapshot; the horizon is "
    "twelve months. Success criteria were fixed before modelling: AUC of at least 0.75, recall of at "
    "least 0.60 at 25% capacity, a Brier score no worse than 0.15, and a disparate impact ratio "
    "inside 0.80–1.25 for gender, age band and region. Age band is a fairness slice, never a feature."
)
body(
    "The business target has no label. Module 2 planned to derive churn from core-banking closure "
    "records; Module 3 recorded them as never supplied and shipped churn_label as a nullable "
    "placeholder. It is still null. Inventing one was rejected: a fabricated outcome makes every "
    "metric meaningless and contradicts Module 1's ban on synthetic customer records."
)
body(
    "The executable target is a necessary-condition probe: high_value_flag, balance at or above the "
    "75th percentile (25.0% prevalence), measured on the same day as the features. If the feature set "
    "cannot rank customers on a contemporaneous outcome, it cannot rank them twelve months ahead. A "
    "pass would not prove a churn model works; a failure proves it cannot. The probe is never "
    "described as a churn model and carries no business decision."
)

table(
    ["Element", "Definition"],
    [
        ["Business target", "12-month customer churn (Module 1 and Module 2)"],
        ["Label status", "0 of 5,155 rows; closure feed not supplied (Module 3, RAID I2)"],
        ["Executed target", "high_value_flag = balance ≥ 75th percentile (TR-05)"],
        ["Unit of analysis", "Customer account at the 2015-12-31 snapshot"],
        ["Prediction horizon", "12 months (business); same-day (probe)"],
        ["Success criteria", "AUC ≥ 0.75; recall ≥ 0.60 at 25% capacity; Brier ≤ 0.15; DI 0.80–1.25"],
        ["Protected attributes", "Gender, age band, region"],
    ],
    "Table 1. Target register. The business target and the executed probe are kept separate so that no reader can mistake one for the other.",
    widths=[1.6, 4.8],
)

# ---------------------------------------------------------------- 2
heading("2. Data Readiness and Feature Set")
body(
    "The frame is the Module 3 gold table: 5,155 rows, 25 columns. It combines 4,014 source records "
    "with 1,141 rows created to meet the 5,000-record floor. Those rows were generated by sampling "
    "each column independently from its marginal, then adding noise. Independent sampling destroys "
    "the joint distribution, so the synthetic block cannot reproduce relationships between age, "
    "region, job class and balance. The rows are unflagged and cannot be separated afterwards."
)
body(
    "Preparation was deliberately minimal: one-hot encoding with a dropped reference for the three "
    "categoricals, standardisation for age and tenure, no interactions, no target encoding, no "
    "derived balance features. Minimalism is a leakage control; every extra transformation is "
    "another way to smuggle the label into the design matrix."
)
table(
    ["Column", "Role", "Reason"],
    [
        ["gender, age, region, job_classification", "Feature", "The five candidate predictors; gender, age and region are also audited"],
        ["tenure_days", "Feature", "Snapshot minus join date; the only time-based signal"],
        ["balance", "Leakage", "Parent of the label; including it returns AUC 0.9999"],
        ["balance_band, high_value_flag", "Leakage / target", "Deterministic encodings of balance and of the label"],
        ["is_minor, marketing_eligible", "Excluded", "Deterministic functions of age; would recover age exactly"],
        ["balance_imputed, balance_outlier", "Leakage", "Balance-derived quality flags; encode the outcome"],
        ["customer_key, crm_ref", "Identifier", "No predictive meaning; grouping and audit only"],
        ["churn_label", "Target", "100% null; cannot be fitted"],
        ["recommended_product_family", "Excluded", "Output of the Module 3 rules engine, not an input"],
    ],
    "Table 2. Feature register (abridged). The full register, with a reason for all 25 columns, is exported to artifacts/feature_register.json.",
    widths=[2.2, 1.0, 3.2],
)
body(
    "Leakage prevention is demonstrated, not asserted. A deliberately naive model with balance added "
    "back scores 0.9999 (95% CI 0.9998–1.0000), because the label is a quantile of that column. The "
    "honest model, with balance and its three derived encodings removed, scores 0.516. Figure 1 "
    "shows both. A headline metric can be manufactured simply by leaving the answer in the input."
)
figure("fig10_leakage.png", "Figure 1. The leakage trap. Including balance reproduces the label by construction; removing it collapses the model to chance.", width=5.4)
body(
    "Split independence was audited by nearest neighbour in the encoded space. Forty-nine test rows "
    "(6.3%) have an exact feature-space clone in training, and 27.4% have a neighbour within 0.05. "
    "The split is not fully independent. That biases performance upward, making the chance-level "
    "result conservative. The overlap is reported, not quietly accepted."
)
body(
    "Every predictor was tested against the probe target. No association survives: Cramér's V at or "
    "below 0.025, all p-values at or above 0.18. Balance is independent of every predictor — "
    "Kruskal–Wallis p = 0.089 for region and at least 0.53 elsewhere; r = −0.001 for age and −0.018 "
    "for tenure. Region and age are coupled, however: 81% of 55–64-year-olds are in Scotland, so any "
    "model using region inherits an age proxy. That is the ETH-01 pathway in the Module 1 risk "
    "register, and it is why the fairness slice matters even when the model has no signal."
)
figure("fig1_signal_audit.png", "Figure 2. The outcome is independent of the predictors. Left: balance against age, with r = −0.0006. Right: high-value base rate by gender, with 95% bootstrap intervals.")
table(
    ["Predictor", "Test vs target", "Effect size", "p", "Balance association"],
    [
        ["gender", "χ²", "Cramér's V 0.019", "0.178", "Kruskal–Wallis p = 0.535"],
        ["region", "χ²", "Cramér's V 0.025", "0.379", "Kruskal–Wallis p = 0.089"],
        ["job_classification", "χ²", "Cramér's V 0.014", "0.816", "Kruskal–Wallis p = 0.650"],
        ["age", "point-biserial", "r = 0.009", "0.531", "Pearson r = −0.001, p = 0.963"],
        ["tenure_days", "point-biserial", "r = 0.003", "0.813", "Pearson r = −0.018, p = 0.208"],
    ],
    "Table 3. Signal audit. No predictor is associated with the outcome, and none explains balance.",
    widths=[1.3, 1.0, 1.3, 0.6, 2.2],
)

# ---------------------------------------------------------------- 3
heading("3. Train/Test Protocol and Baseline")
body(
    "The split is stratified 70/15/15: 3,607 training rows, 774 validation and 774 test, with "
    "positive rates of 0.250, 0.249 and 0.251. Tuning used five-fold stratified cross-validation "
    "inside training. Validation chose thresholds and compared candidates; test was touched once, "
    "after every choice was fixed. The seed is 42 throughout."
)
body(
    "Three operating points are reported because a threshold is a business decision. The 0.50 rule "
    "is reported for transparency; the F1 optimum because an unconstrained search would pick it; the "
    "primary point is capacity-matched at the 75th percentile of validation scores (0.285), flagging "
    "the top quarter of the book. Baselines anchor the comparison: majority accuracy 0.749, "
    "prior-probability Brier 0.188, chance AUC 0.500."
)

# ---------------------------------------------------------------- 4
heading("4. Model Development")
body(
    "Three algorithms span the bias–variance space rather than chasing a leaderboard. Logistic "
    "regression is the linear, interpretable baseline with L2 regularisation and class weighting. "
    "Random forest adds bagged, non-parametric interaction capture. Histogram gradient boosting is "
    "the boosted leaf-wise family named in Module 2 — the same binned class as XGBoost — and runs in "
    "the core stack without a native runtime."
)
body(
    "Each was tuned by randomised search over 24 configurations and five folds, scored on ROC-AUC "
    "(Table 4). Every run logs hyperparameters, cross-validation and test metrics, signature and "
    "feature register to MLflow. Four runs are tracked; the selected model is registered as "
    "ban6800_high_value_probe version 1 with alias withheld and decision_use = prohibited. The "
    "registry records the rejection rather than concealing it."
)
table(
    ["Algorithm", "Search space", "Best configuration", "CV AUC"],
    [
        ["Logistic regression", "C: 10⁻³–10²; class weight: none/balanced", "C = 1.11, balanced", "0.474"],
        ["Random forest", "300–500 trees; depth 2–None; leaf 1–50; features √p/0.5/1.0", "300 trees, depth None, leaf 1, features 0.5", "0.492"],
        ["Gradient boosting", "100–400 iterations; learning rate 0.01–0.1; leaves 3–31; L2 0–10", "400 iterations, lr 0.1, 15 leaves, depth 2, leaf 100", "0.492"],
    ],
    "Table 4. Tuning. The best cross-validated AUC is below chance for every algorithm.",
    widths=[1.3, 2.5, 2.0, 0.7],
)
body(
    "Tuning is itself diagnostic. A 24-candidate search across three families would be expected to "
    "find even a weak relationship. The best cross-validated AUC is 0.492 — below chance. Adding "
    "capacity does not create information."
)

# ---------------------------------------------------------------- 5
heading("5. Performance Evaluation and Validation")
best = TRAINING["best_model"]
best_result = TRAINING["results"][best]
body(
    "Table 5 gives held-out results with bootstrap intervals and a one-sided permutation test of "
    "AUC = 0.5. All three intervals include 0.5. The random forest's p = 0.057 is closest; it does not "
    "survive correction for the twelve comparisons made, and its 0.537 is a 3.7-point lift on a coin."
)
rows = []
for name, display in (("logistic_regression", "Logistic regression"), ("random_forest", "Random forest"), ("gradient_boosting", "Gradient boosting")):
    result = TRAINING["results"][name]
    test = result["test"]
    rows.append([
        display,
        f"{test['roc_auc']:.3f}",
        f"{result['auc']['ci_lower']:.3f}–{result['auc']['ci_upper']:.3f}",
        f"{test['pr_auc']:.3f}",
        f"{test['brier']:.3f}",
        f"{test['precision']:.3f}",
        f"{test['recall']:.3f}",
        f"{result['permutation']['p_value_one_sided']:.3f}",
    ])
rows.append(["Majority / prior", "0.500", "—", "0.251", "0.188", "—", "—", "—"])
table(
    ["Model", "AUC", "95% CI", "PR-AUC", "Brier", "Precision", "Recall", "p"],
    rows,
    "Table 5. Held-out test performance (n = 774) at the capacity-matched operating point. Precision and recall are reported at each model's own threshold; AUC, PR-AUC and Brier are threshold-free.",
    widths=[1.5, 0.6, 1.1, 0.7, 0.6, 0.8, 0.6, 0.5],
)
body(
    f"The selected model is gradient boosting. At the capacity threshold of "
    f"{TRAINING['thresholds'][best]:.3f} it selects 24.2% of the test book with precision 0.273, "
    "recall 0.263, F1 0.268 and accuracy 0.640 — the base rate dressed as a model; a random 24% "
    "sample would do as well. At 0.50 it selects nobody, and accuracy 0.749 is exactly the majority "
    "baseline. A threshold can only act on ordering, and the ordering carries no information."
)
body(
    "Calibration fails the same way. Brier is 0.189 against 0.188 for the prior; 67% of scores fall "
    "within 0.05 of the base rate; scores range 0.10–0.42 and never approach the 0.75 high-risk band. "
    "The learning curve is flat, ruling out sample size. Class imbalance (25/75) was handled with "
    "class weights rather than resampling, consistent with Module 1's ban on synthetic records. "
    "PR-AUC 0.277 against 0.251 prevalence confirms no minority-class skill."
)
figure("fig3_roc_pr.png", "Figure 3. ROC and precision–recall curves on the held-out test set. All three models track the chance diagonal; the precision–recall curves collapse onto the base rate.")
figure("fig5_confusion.png", "Figure 4. Confusion matrices at each model's capacity-matched threshold. Errors are dominated by false positives, which is what a near-constant score produces at a 24% capacity cut-off.")
figure("fig6_learning_curve.png", "Figure 5. Learning curve for the random forest. The validation curve is flat at chance, so the null result is not a sample-size problem.")
body(
    "Leakage was re-checked after modelling: no feature is derived from balance, the label or the "
    "rules engine, and a contract test enforces the register. The one unresolved issue is the "
    "feature-space overlap, which inflates rather than deflates performance."
)

# ---------------------------------------------------------------- 6
heading("6. Explainable AI and Fairness Analysis")
body(
    "SHAP values were computed with TreeExplainer on the selected model. Additivity holds to "
    "3.3 × 10⁻¹⁵, so the explanations are numerically exact. Leading features are tenure (mean "
    "|SHAP| 0.165), age (0.093) and white-collar job class (0.040). The ranking survives refitting "
    "— mean Spearman 0.75 across five bootstrap refits, minimum 0.57 — but it is a stable ranking of "
    "effects too small to change a decision. Stability is not validity."
)
figure("fig7_shap_summary.png", "Figure 6. SHAP summary for the selected model. Tenure and age dominate, but the effects are small relative to the log-odds spread and describe a model that cannot rank customers.", width=6.0)
body(
    "LIME on the same three customers disagrees with SHAP on all three: rank correlations of −0.90, "
    "−0.26 and −0.07. When two established local methods disagree on the sign of the same feature, "
    "neither should be shown to a customer. This is Rudin's argument in practice: post-hoc "
    "explanation is not a substitute for an interpretable model."
)
body(
    "DiCE found no counterfactuals because the score surface is almost flat. An exhaustive grid over "
    "one- and two-feature changes found thirteen. Their content is the finding: the median customer "
    "crosses the threshold when tenure moves from 84 to 150 days — and when it moves from 84 to 60. "
    "A rule pointing both ways is not a rule, so no coherent recourse exists."
)
body(
    "Fairlearn was run across gender, age band and region at the capacity threshold. Gender passes: "
    "parity difference 0.033, impact ratio 0.871, equalized odds 0.130. Age band fails narrowly at "
    "0.766, with 16–24 and 55–64 underpowered at 51 and 61 test rows. Region fails decisively: impact "
    "ratio 0.25, equalized odds 0.493, Northern Ireland 9.6% against Wales 38.5%. Intervals overlap "
    "for the smallest groups; the England–Wales gap does not."
)
figure("fig13_fairness_selection.png", "Figure 7. Selection rates by protected group at the capacity-matched threshold, with 95% bootstrap intervals. Region varies by a factor of four.")
body(
    "The model is not biased; it has no signal with which to be biased. The decision rule is biased. "
    "A capacity cut-off inside a noise band turns meaningless score differences into a four-to-one "
    "regional selection ratio. An audit that inspected only the model — AUC, calibration, SHAP — "
    "would have found nothing wrong. The harm appears when the score becomes an allocation. That is "
    "the module's central lesson."
)
body(
    "Mitigation was attempted, not assumed. ThresholdOptimizer cut the region parity difference from "
    "0.289 to 0.077 and equalized odds from 0.493 to 0.255, at a cost of 13 accuracy points (0.640 to "
    "0.508). It barely improved gender and worsened the age-band gap. Paying 13 points to equalise a "
    "noise-driven gap is indefensible; the correct mitigation is to withhold. The Model Card records "
    "that decision and is served at /model-card."
)

# ---------------------------------------------------------------- 7
heading("7. Interpretation, Risks and Monitoring Hooks")
body(
    "What the model learned is a partition of noise around tenure and age. The splits reduce training "
    "impurity but do not survive out of sample. Telling a retention team that tenure drives high-value "
    "status would be malpractice when the relationship is an artefact of a flexible function fitted "
    "to a flat surface. The honest interpretation is that the extract contains no usable behavioural "
    "signal."
)
body(
    "The consequence for Module 1 is direct. A model that cannot rank customers cannot support a 15% "
    "churn reduction or a 22% cross-sell lift. The prescriptive engine depends on a calibrated risk "
    "score; without one it would allocate offers on noise, attaching the appearance of evidence to an "
    "arbitrary decision."
)
table(
    ["Risk", "Evidence in this pack", "Control"],
    [
        ["ETH-01 proxy discrimination", "Region–age coupling; region DI 0.25", "Withhold; audit the decision rule, not only the model"],
        ["ETH-03 over-automation", "Scores look precise but carry no signal", "Human approval; decision_use = prohibited in the API"],
        ["ETH-04 drift", "PSI 0.019 but 34% decision flips under perturbation", "Monitor decisions, not only score distributions"],
        ["Provenance", "1,141 unflagged synthetic rows; 6.3% exact feature clones", "Add a synthetic marker before any re-use"],
        ["Small-group inference", "Northern Ireland n = 52; 16–24 n = 51", "Report as underpowered, never as passing"],
        ["Explanation misuse", "SHAP/LIME rank agreement negative", "Do not expose local explanations to customers"],
    ],
    "Table 6. Risk register update. Each risk is tied to a measured result rather than to a generic warning.",
    widths=[1.6, 2.5, 2.3],
)
body(
    "Monitoring hooks are broader than Module 2 planned. PSI with retraining at 0.25. Monthly AUC "
    "with a 0.60 floor, escalating after two breaches. Monthly fairness audit with bootstrap "
    "intervals, where groups below 100 rows are reported as underpowered. A decision-flip monitor "
    "with a 10% warning line — the observed 34% is the strongest argument that a low PSI does not "
    "mean a stable decision. Quarterly SHAP drift review. Monitoring must test the decision, not only "
    "the score."
)

# ---------------------------------------------------------------- 8
heading("8. Decision and Conditions for Release")
body(
    "The release gate was fixed before results were known. It fails on four of seven criteria: "
    "discrimination, calibration, region fairness and actionability. The model is withheld, the "
    "registry alias records it, and the API stamps decision_use = prohibited on every response."
)
table(
    ["Criterion", "Threshold", "Observed", "Verdict"],
    [
        ["Discrimination (AUC)", "≥ 0.75", "0.516 (0.471–0.562)", "Fail"],
        ["Recall at 25% capacity", "≥ 0.60", "0.263", "Fail"],
        ["Calibration (Brier)", "≤ 0.15", "0.189", "Fail"],
        ["Fairness, all attributes", "DI 0.80–1.25", "Region 0.25; age 0.77", "Fail"],
        ["Leakage controls", "No label-derived feature", "Enforced by contract test", "Pass"],
        ["Counterfactual recourse", "At least one coherent path", "Contradictory", "Fail"],
        ["Reproducibility", "Seed + manifest + registry", "Seed 42; manifest and registry present", "Pass"],
    ],
    "Table 7. Release gate. The gate was fixed before modelling; the verdicts are the measured results, not a post-hoc rationalisation.",
    widths=[1.9, 1.5, 2.1, 0.8],
)
body(
    "Release is conditional on data remediation, not further tuning. Four conditions are necessary: "
    "a signed-off churn definition with closure records; transaction and product-holding history; a "
    "persistent synthetic-row marker; and an external validation split that post-dates the training "
    "snapshot. Until then, the correct deliverable is evidence that they are missing."
)
body(
    "Module 5 inherits a working API, a Model Card and a dashboard with a withheld banner. That is "
    "less comfortable than an ROC curve at 0.85 and more useful. It enables a stakeholder "
    "conversation about data readiness rather than about a number that would not survive contact with "
    "a customer."
)
body(
    "Limitations are stated plainly. The probe is not churn. The extract is partly synthetic and its "
    "joint structure was destroyed at generation. It is a single snapshot with no behavioural "
    "history. Two groups are too small to audit conclusively. Every metric describes the extract, not "
    "UK customers. Within those limits the finding is robust: three algorithms, three operating "
    "points, a permutation test and a leakage control all agree. The model does not work, and saying "
    "so is the validation."
)

# ---------------------------------------------------------------- references
heading("References")
references = [
    "Barocas, S., Hardt, M., & Narayanan, A. (2023). Fairness and machine learning: Limitations and opportunities. MIT Press.",
    "Bird, S., Dudík, M., Edgar, R., Horn, B., Lutz, R., Milan, V., Sameki, M., Wallach, H., & Walker, K. (2020). Fairlearn: A toolkit for assessing and improving fairness in AI. Microsoft Research.",
    "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324",
    "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785–794. https://doi.org/10.1145/2939672.2939785",
    "DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated receiver operating characteristic curves: A nonparametric approach. Biometrics, 44(3), 837–845.",
    "Financial Conduct Authority. (2023). Consumer Duty: Guidance for firms (FG22/5). FCA.",
    "Information Commissioner's Office. (2022). AI and data protection: Guidance. ICO.",
    "Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence, 2(1), 56–67.",
    "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems, 30, 4765–4774.",
    "Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., & Gebru, T. (2019). Model cards for model reporting. Proceedings of the Conference on Fairness, Accountability, and Transparency, 220–229.",
    "Mothilal, R. K., Sharma, A., & Tan, C. (2020). Explaining machine learning classifiers through diverse counterfactual explanations. Proceedings of the Conference on Fairness, Accountability, and Transparency, 607–617.",
    "Obermeyer, Z., Powers, B., Vogeli, C., & Mullainathan, S. (2019). Dissecting racial bias in an algorithm used to manage the health of populations. Science, 366(6464), 447–453.",
    "Patrick, N., & Kumar, S. A. (2026). Understanding customer churn in retail banking through explainable predictive analytics: Evidence of a product paradox. Journal of Computing Theories and Applications, 3(4), 473–486.",
    "Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). 'Why should I trust you?' Explaining the predictions of any classifier. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 1135–1144.",
    "Rudin, C. (2019). Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. Nature Machine Intelligence, 1(5), 206–215.",
    "Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J.-F., & Dennison, D. (2015). Hidden technical debt in machine learning systems. Advances in Neural Information Processing Systems, 28, 2503–2511.",
    "Wachter, S., Mittelstadt, B., & Russell, C. (2017). Counterfactual explanations without opening the black box: Automated decisions and the GDPR. Harvard Journal of Law & Technology, 31(2), 841–887.",
    "Zhang, Y., & Benyoucef, M. (2021). Data-driven customer relationship management in banking: Opportunities and ethical considerations. International Journal of Information Management, 58, 102312.",
]
for reference in references:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.left_indent = Inches(0.4)
    paragraph.paragraph_format.first_line_indent = Inches(-0.4)
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.paragraph_format.line_spacing = 1.0
    run = paragraph.add_run(reference)
    run.font.size = Pt(9.5)
    run.font.color.rgb = INK

# ---------------------------------------------------------------- appendix
heading("Appendix: Artefact Index")
body(
    "The report is a summary of measured artefacts. Every number above can be regenerated with "
    "`python -m src.run_all`; every table and figure is written to the project folder.",
    size=10.5,
)
appendix_rows = [
    ["MLflow tracking and registry", "mlruns/mlflow.db; docs/MLFLOW_EVIDENCE.md; fig16"],
    ["SHAP analysis notebook", "notebooks/01_shap_analysis.ipynb (executed)"],
    ["SHAP summary and local plots", "artifacts/figures/fig7–fig12"],
    ["Fairness metrics and mitigation", "docs/FAIRNESS_REPORT.md; fig13, fig14"],
    ["Counterfactuals", "artifacts/counterfactuals.json"],
    ["Sensitivity and PSI", "artifacts/sensitivity_report.json; fig15"],
    ["Model Card", "docs/MODEL_CARD.md"],
    ["Serialized model", "models/model.joblib"],
    ["FastAPI service", "app/main.py; /predict, /health, /model-card, /metrics"],
    ["Contract and evidence tests", "tests/ (37 passing)"],
    ["Run manifest and hashes", "artifacts/run_manifest.json"],
]
table(["Deliverable", "Location"], appendix_rows, "Table A1. Submission index.", widths=[2.6, 3.8])

doc.save(OUT)

body_total = sum(BODY_WORDS)
print(f"wrote {OUT}")
print(f"body words: {body_total}")
print(f"tables: {len(doc.tables)}  paragraphs: {len(doc.paragraphs)}")
