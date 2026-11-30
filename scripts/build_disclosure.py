"""Build the Module 4 AI Disclosure Form, matching the Module 3 layout."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "AI_Disclosure_Module4_JudeOkonkwo.docx"

TEAL = RGBColor(0x1F, 0x8A, 0x9C)
NAVY = RGBColor(0x0F, 0x2A, 0x47)
SLATE = RGBColor(0x5B, 0x66, 0x70)
INK = RGBColor(0x1F, 0x29, 0x33)


def shade(cell, color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    tc_pr.append(shd)


def para(text: str, size: float = 9.5, bold: bool = False, color=INK, space_after: float = 4, italic: bool = False):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.12
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    return p


def section(text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run(text)
    run.font.size = Pt(11)
    run.bold = True
    run.font.color.rgb = NAVY


def bullet(text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.1
    run = p.add_run(text)
    run.font.size = Pt(9.5)
    run.font.color.rgb = INK


doc = Document()
section_obj = doc.sections[0]
section_obj.page_width = Inches(8.5)
section_obj.page_height = Inches(11)
section_obj.left_margin = Inches(0.85)
section_obj.right_margin = Inches(0.85)
section_obj.top_margin = Inches(0.75)
section_obj.bottom_margin = Inches(0.75)

normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(10)

# header identity table
table = doc.add_table(rows=2, cols=4)
table.alignment = WD_TABLE_ALIGNMENT.CENTER
table.style = "Table Grid"
table.autofit = False
col_widths = [Inches(1.5), Inches(2.3), Inches(0.8), Inches(1.3)]
for row in table.rows:
    for index, width in enumerate(col_widths):
        row.cells[index].width = width
grid = table._tbl.tblGrid
for grid_col, width in zip(grid.gridCol_lst, col_widths):
    grid_col.set(qn("w:w"), str(int(width.twips)))
headers = ["Learner Name", "Course", "Module", "Date"]
values = ["Okonkwo Jude Samson", "BAN6800 Data Analytics Capstone", "Module 4", "29 November 2026"]
for index, text in enumerate(headers):
    cell = table.rows[0].cells[index]
    cell.text = ""
    p = cell.paragraphs[0]
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(8.5)
    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    shade(cell, "0F2A47")
for index, text in enumerate(values):
    cell = table.rows[1].cells[index]
    cell.text = ""
    p = cell.paragraphs[0]
    run = p.add_run(text)
    run.font.size = Pt(8.5)
    run.font.color.rgb = INK

eyebrow = doc.add_paragraph()
eyebrow.paragraph_format.space_before = Pt(16)
run = eyebrow.add_run("AI DISCLOSURE FORM  |  MODULE ASSESSMENT")
run.bold = True
run.font.size = Pt(9)
run.font.color.rgb = TEAL

title = doc.add_paragraph()
run = title.add_run("BAN6800 — Module 4: Predictive Model Development & Validation Pack")
run.bold = True
run.font.size = Pt(13)
run.font.color.rgb = NAVY

subtitle = doc.add_paragraph()
run = subtitle.add_run("Nexford University · Okonkwo Jude Samson · 29 November 2026")
run.font.size = Pt(9)
run.font.color.rgb = SLATE

section("1. Did you use any AI tool(s) to assist with this assignment?")
para(
    "Yes. AI was used as a coding and drafting assistant for the validation pack. The choice of "
    "target, the decision to withhold the model, the interpretation of the fairness results and every "
    "verified number remain my own. No course content, assessment brief or instructor material was "
    "pasted into the tool; the working material was my own Module 1–3 files and public documentation."
)
para("Tools used and the purpose of each:", space_after=2)
bullet(
    "DeepSeek Harness coding agent (DeepSeek V4.1 Flash) — auditing the Module 3 gold table, writing "
    "the data contracts, training, evaluation, SHAP/LIME/counterfactual, fairness, sensitivity and "
    "FastAPI modules, running the MLflow experiments, producing the figures and executing the SHAP "
    "notebook."
)
bullet(
    "The same agent — drafting the report and this disclosure from the measured artefacts, and "
    "generating the Word documents from a reproducible build script rather than by hand."
)
bullet(
    "scikit-learn, MLflow, SHAP, LIME, DiCE, Fairlearn, FastAPI and pytest are open-source libraries "
    "used by the code. They are not AI assistants and are recorded in requirements.txt."
)

section("2. Initial prompt(s) and how the output was refined")
para("Initial prompt:", space_after=2)
para(
    "“let work on module 4 '/Users/mac/Documents/workstation/2026/work/vision/"
    "Ban6800_Module4_Assignment_WIP.docx'”",
    italic=True,
)
para(
    "The first response was an investigation of the dataset rather than a document. It reported that "
    "churn_label was null in all 5,155 rows and that balance was independent of every candidate "
    "predictor. The work was then redirected to a folder named module 4, and the scope was agreed "
    "before any writing began.",
    space_after=4,
)
para("Refinement steps, in the order they happened:", space_after=2)
bullet(
    "All work was consolidated inside ‘module 4/’, with code, artefacts, report and disclosure "
    "together, rather than scattered at the workspace root."
)
bullet(
    "Directed that no churn label be invented. The agent proposed a documented shadow label; I "
    "rejected it because a fabricated outcome would make every metric meaningless and would breach "
    "Module 1's position on synthetic records."
)
bullet(
    "Chose the null-result validation pack: prove the model cannot work, then deliver the full "
    "technical stack so the verdict is evidenced rather than asserted."
)
bullet(
    "The target was defined as a necessary-condition probe rather than a substitute business goal, "
    "and the report says so in every section where the probe appears."
)
bullet(
    "The first SHAP run was rejected: additivity had been computed in probability space and produced "
    "an error of 2.28. The correction to log-odds reduced it to 3.3 × 10⁻¹⁵."
)
bullet(
    "The first operating threshold was rejected: the F1-optimal search selected 94% of the book. It "
    "was replaced with a capacity-matched threshold at the training prevalence (25%), with the 0.50 "
    "and F1 points still reported for transparency."
)
bullet(
    "Fairness coverage was extended to age band after the first pass silently omitted it because "
    "age_band is not a model feature. Sensitive attributes are now sourced from the gold frame, not "
    "the design matrix."
)
bullet(
    "Mitigation was extended to region, not only gender, after region was the attribute that breached "
    "the four-fifths rule."
)
bullet(
    "DiCE's empty result was treated as insufficient. A deterministic counterfactual grid showed that "
    "tenure moves in both directions cross the threshold — the strongest evidence that the model is "
    "fitting noise."
)
bullet(
    "A near-duplicate audit was added after noticing that Module 3's augmentation could place clones "
    "across the split. The first draft claimed none existed; the audit found 49 exact clones (6.3%), "
    "and the claim was corrected."
)
bullet(
    "Every number in the report is read from the artefact JSON rather than typed from memory, and the "
    "report is regenerated by script after each change."
)

section("3. Sources consulted to verify the AI-generated content")
para("Documentation used to check that the generated code was correct rather than merely plausible:", space_after=2)
bullet("MLflow 3 documentation (https://mlflow.org/docs) — tracking URIs, the model registry, aliases and the skops serialization guard.")
bullet("SHAP documentation (https://shap.readthedocs.io) — TreeExplainer behaviour for histogram gradient boosting, additivity in log-odds, and waterfall plots.")
bullet("LIME documentation (https://lime-ml.readthedocs.io) — tabular explainer configuration and local surrogate weights.")
bullet("DiCE documentation (https://interpretable-ml.org/dice-ml) — counterfactual generation and the permitted-range interface.")
bullet("Fairlearn documentation (https://fairlearn.org) — MetricFrame, demographic parity, equalized odds and ThresholdOptimizer semantics.")
bullet("scikit-learn documentation (https://scikit-learn.org) — HistGradientBoostingClassifier parameters, calibration curves and learning curves.")
bullet("FastAPI documentation (https://fastapi.tiangolo.com) — request validation, response models and TestClient behaviour.")
bullet("Financial Conduct Authority (2023) Consumer Duty and ICO (2022) AI guidance — the fairness, explainability and human-approval requirements carried from Module 1.")

para("Empirical verification performed on the delivered work:", space_after=2)
bullet("Ran the full pipeline end to end; confirmed 5,155 rows, a 0% churn label, a test AUC of 0.515 and a 95% interval of 0.471–0.562.")
bullet("Ran the pytest suite: 37 tests passing, covering the feature contract, split integrity, API behaviour and the evidence claims in the report.")
bullet("Reproduced the leakage demonstration independently: 0.9999 with balance, 0.516 without it.")
bullet("Checked the fairness report against the Fairlearn output: region disparate impact 0.25, gender 0.871, age band 0.766.")
bullet("Re-ran the pipeline from a clean MLflow registry and confirmed that the reported numbers are stable under the fixed seed.")
bullet("Executed the SHAP notebook and confirmed there are no error outputs and that both plots render.")

section("4. Critical evaluation of the AI output")
para("Strengths:", space_after=2)
bullet("It found the two data problems — no label and no learnable signal — before writing a model, which prevented a fabricated churn result.")
bullet("It produced reproducible code: fixed seeds, a hashed run manifest, a contract test that blocks leakage columns, and a report generated from artefacts rather than prose.")
bullet("It responded well to challenge. Each of the errors below was found by inspecting the output and was corrected in code, not papered over in the text.")
para("Weaknesses found and corrected:", space_after=2)
bullet("The first SHAP additivity check compared log-odds contributions with probabilities, producing a meaningless 2.28 error. Corrected to the log-odds space.")
bullet("The first threshold selection was degenerate: maximising F1 on validation selected 94% of the book. Replaced with a capacity-matched threshold and two transparency points.")
bullet("The first fairness pass omitted age band because it confused ‘not a model feature’ with ‘not auditable’. Corrected by sourcing sensitive attributes from the gold frame.")
bullet("DiCE returned no counterfactuals and the first draft treated that as the finding. The deterministic grid showed the real finding: contradictory recourse.")
bullet("The first near-duplicate note claimed no exact clones; the distance audit found 49. The note and the report were corrected.")
bullet("Early prose over-claimed — ‘proves the data has no signal’ — when the correct claim is ‘no evidence of signal at this sample size’. The language was tightened throughout.")
para("Modifications made to the output:", space_after=2)
bullet("Changed the deliverable from a churn model to a withheld probe with a documented release gate.")
bullet("Replaced the leaky headline metric with the honest one and kept the leaky run visible as evidence.")
bullet("Added region mitigation, the counterfactual grid, the near-duplicate audit and the decision-flip monitor after reviewing the first results.")

section("5. Ethical use and declaration")
para(
    "The AI was used to compute, to draft and to check — not to decide. I reviewed the target "
    "definition, the decision to withhold, the fairness interpretation and every figure before "
    "submission. The dataset is pseudonymous and partly synthetic; no real customer data left the "
    "machine, and no customer-level output was produced. Where the AI's first answer was wrong, the "
    "correction is recorded above rather than removed from the history."
)
para(
    "I confirm that this disclosure is accurate, that I reviewed and take responsibility for all "
    "AI-assisted output submitted, and that the artefacts described above execute and produce the "
    "results reported.",
    space_after=16,
)
para("Signed:  ______________________________          Date:  29 November 2026")

doc.save(OUT)
print(f"wrote {OUT}")
