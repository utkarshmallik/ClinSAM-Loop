"""Fill the Project Handbook and the Major Project Validation Form from the college templates.

    python docs/review1/tools/make_forms.py

Writes docs/review1/Project_Handbook.docx and docs/review1/Major_Project_Validation_Form.docx.

Facts come from docs/project_brief.md (Review 0), docs/review1/tools/backlog.py (epics, tasks, owners,
dates) and results/ (numbers). Nothing personal or unknown is filled in: mobile numbers, e-mail
addresses, telephone, signatures, photos, panel head, faculty advisor, co-supervisor, the guide meeting
record, collaboration details and the publication target are left blank. BLANKS lists them, and the script
prints the list, so the students can complete them by hand. Because no mobile numbers or e-mails are
written, the generated files are safe to commit. Do not commit copies after filling those fields in.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.shared import Cm, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backlog import BOTH, EPICS, RELEASES, SRISHTI, TASKS, UTKARSH  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results"
OUT_HB = ROOT / "docs" / "review1" / "Project_Handbook.docx"
OUT_VF = ROOT / "docs" / "review1" / "Major_Project_Validation_Form.docx"
HLD = ROOT / "docs" / "review1" / "figures" / "fig1_hld.png"

TITLE = "ClinSAM-Loop: Confidence-Aware Learning from Clinician Feedback for Medical Image Segmentation"
GUIDE = "Dr. M. S. Abirami"
REG = {UTKARSH: "RA2311047010079", SRISHTI: "RA2311047010102"}
DEPT = "Computational Intelligence (CINTEL)"
TEAM_FILL = "[to be filled in by the team]"

BLANKS: list[str] = []


# ----------------------------------------------------------------------------------------------- helpers
def put(cell, text, size=10, bold=False):
    """Replace a cell's text, keeping its first paragraph (and so its style). '\n' starts a new paragraph."""
    paras = cell.paragraphs
    for p in paras[1:]:
        p._element.getparent().remove(p._element)
    p = paras[0]
    for r in p.runs:
        r._element.getparent().remove(r._element)
    for i, line in enumerate(str(text).split("\n")):
        if i:
            p = cell.add_paragraph()
        run = p.add_run(line)
        run.font.size = Pt(size)
        run.bold = bold


def tick(cell, option):
    """Turn '☐ option' into '☒ option' inside the cell, run by run, keeping the formatting."""
    for p in cell.paragraphs:
        for r in p.runs:
            if f"☐ {option}" in r.text:
                r.text = r.text.replace(f"☐ {option}", f"☒ {option}")
                return
        if f"☐ {option}" in p.text:               # the box and the words are in different runs
            full = p.text.replace(f"☐ {option}", f"☒ {option}")
            for r in p.runs[1:]:
                r._element.getparent().remove(r._element)
            p.runs[0].text = full
            return
    raise ValueError(f"option {option!r} not found")


def blank(where):
    BLANKS.append(where)


def jload(p):
    return json.loads(p.read_text()) if p.exists() else None


def date(s):
    return datetime.strptime(s, "%d %b %Y")


def results_line() -> str:
    st = jload(RES / "stream" / "clinsam_sam2" / "kvasir" / "summary.json")
    if not st:
        return "[PENDING – run notebooks/colab_run.ipynb]"
    a = st["across_seeds"]
    return (f"Sprint 1 result: on 1,000 Kvasir-SEG images (3 stream orders), ClinSAM-Loop reached Dice "
            f"{a['ours_dice']['mean']:.4f} ± {a['ours_dice']['std']:.4f} against {a['sambox_dice']['mean']:.4f} for "
            f"frozen SAM 2 alone.")


def carbon_line() -> str:
    p = RES / "emissions.csv"
    if not p.exists():
        return "[PENDING – run notebooks/colab_run.ipynb]"
    with p.open(newline="") as f:
        em = list(csv.DictReader(f))
    return (f"measured with CodeCarbon: {len(em)} Sprint 1 GPU runs, "
            f"{sum(float(r['energy_consumed']) for r in em):.4f} kWh, "
            f"{sum(float(r['emissions']) for r in em):.5f} kg CO2-eq (results/emissions.csv)")


# -------------------------------------------------------------------------------------------- content
MISSION = ("To build a medical image segmentation assistant that learns from every clinician correction, tells "
           "the clinician which of its outlines are likely wrong, and so reduces the time clinicians spend "
           "checking and correcting AI outlines of skin lesions and colon polyps.")

PROBLEM = [
    "Problem. AI segmentation models such as the Segment Anything Model (SAM) often produce inaccurate outlines "
    "on medical images, because lesions are blurry, low-contrast and irregular in shape. Clinicians must "
    "correct these outlines, but current models do not learn from the corrections and repeat the same mistakes "
    "on the next patient. They also cannot tell which outlines are likely wrong, so clinicians must check every "
    "image, and the clinician time saved is never measured.",
    "Product. ClinSAM-Loop pairs a frozen SAM 2 with a small auxiliary U-Net that is trained online from each "
    "correction, and fuses their outputs with an adaptive weight. Later sprints add a confidence score from the "
    "agreement of the two models, so that only uncertain cases go to the clinician, an uncertainty heatmap "
    "that shows where to correct, click-based corrections, clinician-effort metrics (NoC@90, review rate), and "
    "a web dashboard.",
    "Data. Public datasets only: Kvasir-SEG and CVC-ClinicDB (colon polyps), ISIC 2018 Task 1 and PH2 (skin "
    "lesions).",
    "Sprint 1 (to Review 1) covers Epics 1 and 2: the data pipeline, the SAM 2 baseline, the AuxOL "
    "reproduction and the SAM 2 online learner. " + "{RESULT}",
]

ASSUMPTIONS = (
    "Assumptions: (1) the ground-truth mask of each public dataset stands in for the clinician's correction, as "
    "in the base paper; real click corrections are simulated from Sprint 2; (2) a box around each lesion is "
    "given; (3) images arrive one at a time, and each is scored before the model learns from it. "
    "Constraints: (1) GPU work runs on the free Google Colab tier (one T4, limited hours) and the datasets on "
    "Google Drive (limited space); (2) public, de-identified data only, used under each dataset's licence; no "
    "patient data is collected; (3) SAM 2 stays frozen; only the 17.3M-parameter U-Net is trained; (4) a "
    "research prototype, not a medical device and not for clinical use."
)

STAKEHOLDERS = (
    "Clinicians who outline lesions (dermatologists, gastroenterologists and endoscopists): the intended users. "
    "Patients with skin lesions or colon polyps: they benefit from faster, more consistent outlines. Hospital "
    "imaging and IT teams: they would host such a tool. Medical-imaging researchers: they reuse the code and "
    "results. The project team, the guide and SRM IST (CINTEL)."
)

# groups of backlog tasks -> one row of "Division of work" (Sprint 1)
GROUPS_S1 = [
    ["T1.1", "T1.2", "T1.3"], ["T1.4", "T1.5", "T1.6"], ["T1.7"], ["T1.8", "T1.9"], ["T1.10", "T1.11"],
    ["T1.12", "T1.13"], ["T2.1", "T2.2", "T2.3"], ["T2.4", "T2.5"], ["T2.6"], ["T2.7"], ["T2.8"],
    ["T1.14", "T2.9", "T2.10", "T2.11"], ["D1", "D2", "D3", "D4", "D10"], ["D5", "D6", "D7", "D8", "D9", "D11"],
]


def who(owner: str) -> str:
    return f"{owner} ({REG[owner]})"


def division_rows() -> list[list[str]]:
    byid = {t[0]: t for t in TASKS}
    out = []
    for g in GROUPS_S1:
        ts = [byid[i] for i in g]
        start = min(date(t[4]) for t in ts)
        end = max(date(t[5]) for t in ts)
        owners = {t[3] for t in ts}
        act = "; ".join(f"{t[2]} ({t[0]})" for t in ts)
        if owners == {UTKARSH} or owners == {SRISHTI}:
            ind, joint = who(owners.pop()), ""
        else:
            named = sorted({o for o in owners if o != BOTH})
            ind = "; ".join(who(o) for o in named) if named and len(owners) > 1 else ""
            joint = f"{who(UTKARSH)}; {who(SRISHTI)}"
        out.append([start.strftime("%d %b %Y"), end.strftime("%d %b %Y"), act, ind, joint])
    return out


def later_rows() -> list[list[str]]:
    rows = []
    for rel in RELEASES[1:]:
        for eid in [e.strip()[:2] for e in rel["epics"].split(",") if e.strip().startswith("E")]:
            e = next(x for x in EPICS if x["id"] == eid)
            rows.append([rel["dates"].split(" – ")[0], rel["dates"].split(" – ")[1].split(";")[0] + ")",
                         f"{rel['sprint']}, Epic {eid[1]} – {e['name']}: {e['objective']}",
                         e["owner"], ""])
        rows.append([rel["dates"].split(" – ")[0], rel["dates"].split(" – ")[1].split(";")[0] + ")",
                     f"{rel['sprint']} release: {rel['release']}. Exit: {rel['exit']}", "",
                     f"{who(UTKARSH)}; {who(SRISHTI)}"])
    return rows


# ------------------------------------------------------------------------------------------- handbook
def build_handbook() -> Path:
    d = Document(str(ROOT / "templates" / "Project_Handbook_template.docx"))
    t0, t1, t2, t3, t4, m1, m2, m3 = d.tables[:8]
    put(t0.cell(0, 2), TITLE, bold=True)
    put(t0.cell(1, 2), "SRM Institute of Science and Technology, Kattankulathur (Department of Computational "
                       "Intelligence); experiments on Google Colab; public datasets only")
    put(t0.cell(5, 2), GUIDE)
    put(t0.cell(6, 2), "Associate Professor")
    put(t0.cell(7, 2), "Computational Intelligence (CINTEL)")
    blank("Handbook: supervisor telephone and e-mail")
    blank("Handbook: co-supervisor and external supervisor columns (if any)")
    for i, s in enumerate((UTKARSH, SRISHTI), 1):
        put(t1.cell(i, 0), s)
        put(t1.cell(i, 1), REG[s])
        put(t1.cell(i, 2), DEPT)
    blank("Handbook: student mobile numbers and e-mail IDs")
    put(t2.cell(0, 3), "Computer Science and Engineering with specialisation in Artificial Intelligence")
    put(t2.cell(4, 0), MISSION)
    rows = [p.replace("{RESULT}", results_line()) for p in PROBLEM]
    for k, text in enumerate(rows):
        put(t2.cell(6 + k, 0), text)
    put(t2.cell(14, 0), ASSUMPTIONS)
    put(t2.cell(16, 0), STAKEHOLDERS)

    for k, r in enumerate(division_rows()):
        for c, v in enumerate(r):
            put(t3.cell(2 + k, c), v, size=9)
    for k, r in enumerate(later_rows()[: len(t4.rows) - 2]):
        for c, v in enumerate(r):
            put(t4.cell(2 + k, c), v, size=9)
    for m, sprint in ((m1, "Sprint 1"), (m2, "Sprint 2"), (m3, "Sprint 3")):
        put(m.cell(0, 3), "Working title of dissertation/research project: " + TITLE, size=9)
    blank("Handbook: Sprint 1 meeting record (dates, supervisors present, progress, agreed work, next meeting). "
          "Write only the meetings that took place")

    # after "Worksheet / Data collection / Observation" and "Journal Publication Details"
    for p in d.paragraphs:
        if p.text.strip().startswith("Worksheet / Data collection"):
            n = d.add_paragraph()
            p._element.addnext(n._element)
            n.add_run("Experiment records are kept in the project repository: results/ (metrics per image, "
                      "summaries, plots, emissions.csv), the Colab notebook notebooks/colab_run.ipynb and the "
                      "Review 1 documents in docs/review1/.").font.size = Pt(10)
        if p.text.strip().startswith("Journal Publication Details"):
            n = d.add_paragraph()
            p._element.addnext(n._element)
            n.add_run("No publication yet. An initial IEEE-format draft is deliverable 11 of Review 1; submission "
                      "is planned in Sprint 3. Target venue: " + TEAM_FILL + ".").font.size = Pt(10)
    blank("Handbook and Validation Form: publication target (venue with indexing, and date)")
    d.save(str(OUT_HB))
    return OUT_HB


# ----------------------------------------------------------------------------------- validation form
GAPS = [
    "Online learning from corrections (AuxOL) chooses which cases a clinician corrects using ground-truth Dice, "
    "which does not exist in a clinic.",
    "Corrections are treated as full, equally reliable masks; real corrections are a few quick, imperfect clicks, "
    "and clinician effort is not measured.",
    "Uncertainty is estimated offline and not used to guide clinicians inside the learning loop; online SAM "
    "learning is untested on dermoscopy (skin cancer).",
]

KEY_REFS = [
    "T. Huang et al., “On-the-fly improving segment anything for medical image segmentation using auxiliary "
    "online learning,” IEEE Trans. Med. Imag., vol. 44, no. 10, 2025.",
    "T. Kontogianni, M. Gygli, J. Uijlings, and V. Ferrari, “Continuous adaptation for interactive object "
    "segmentation by learning from corrections,” in Proc. ECCV, 2020.",
    "B. Lakshminarayanan, A. Pritzel, and C. Blundell, “Simple and scalable predictive uncertainty estimation "
    "using deep ensembles,” in Proc. NeurIPS, 2017.",
    "G. Deng et al., “SAM-U: Multi-box prompts triggered uncertainty estimation for reliable SAM in medical "
    "image,” in Proc. MICCAI Workshops, 2023.",
    "H. Zhu, J. Shi, and J. Wu, “Pick-and-learn: Automatic quality evaluation for noisy-labeled image "
    "segmentation,” in Proc. MICCAI, 2019.",
]

BRIDGE = [
    "A confidence score from the agreement of SAM 2 and the auxiliary U-Net selects cases for review without "
    "ground truth.",
    "Click-based, imperfect corrections with noise-aware online updates; clinician effort measured as NoC@90 and "
    "review rate over time.",
    "An uncertainty heatmap from the disagreement of the two models guides where to correct; evaluation on ISIC "
    "2018 with PH2 as an unseen external test.",
]

OBJECTIVES = [
    "Reproduce AuxOL with frozen SAM-H on the PraNet polyp test split (Kvasir Dice within about 1 point of "
    "Table I) and build the SAM 2 baseline; extend to ISIC 2018 (Dice of 90% or higher).",
    "Flag at least 80% of poor masks (Dice below 85%) using confidence alone, sending fewer than half of images "
    "for review.",
    "Guide corrections with an uncertainty heatmap and cut correction clicks (NoC@90) by at least 20%.",
    "Learn from imperfect and partial feedback, with a Dice drop of 5 points or less on PH2 and CVC-ClinicDB.",
    "Deliver a web dashboard where a clinician uploads, corrects and watches the model improve.",
]

METHOD = [
    "Prepare the public datasets in one layout (images, binary masks); box prompt = tight box of each lesion.",
    "Run frozen SAM 2 (and SAM-H for the reproduction) once per image with the box prompt; cache its logits.",
    "Auxiliary U-Net (17.3M) takes the image crop inside the box plus SAM's mask as a 4th channel.",
    "Fuse on logits: y = sigmoid(α·s + (1 − α)·u); adapt α after each correction (grid search, mean of the last 5).",
    "Online batch of 32 corrected samples (oldest out); one AdamW step per box after each correction.",
    "Prequential evaluation: score each image before learning from it; 3 stream orders; Dice, IoU, HD, HD95.",
    "Confidence score = agreement of SAM 2 and U-Net; only uncertain cases are sent for review (Sprint 2).",
    "Click-correction simulator, noise-aware updates and an uncertainty heatmap; NoC@90 (Sprint 2).",
    "External validation on CVC-ClinicDB and PH2 with the learner frozen; ablations (Sprint 3).",
    "Clinician web dashboard; energy measured with CodeCarbon throughout.",
]

OUTCOMES = [
    "Open-source code (github.com/utkarshmallik/ClinSAM-Loop) with tests and a one-click Colab notebook.",
    "An independent reproduction of AuxOL on SAM-H, and a SAM 2 online learner with prequential results.",
    "A confidence-aware, effort-aware ClinSAM-Loop with results on polyp and skin-lesion datasets.",
    "A clinician web dashboard (upload, correct, watch the model improve).",
    "A research paper submitted to a peer-reviewed venue.",
]

NOVELTY = [
    "Case selection from the agreement of a frozen SAM 2 and an online-trained auxiliary model, with no ground "
    "truth needed.",
    "Learning from imperfect click corrections, with clinician effort (NoC@90, review rate) measured over the "
    "stream.",
    "Online learning for SAM 2 evaluated on dermoscopy (ISIC 2018, PH2) as well as colonoscopy.",
]

TIMELINE = [
    ("Nov 2026", "Literature survey, research gaps, objectives, Review 0 presentation", "RRL 2"),
    ("Jan 2027", "Epics 1–2: data pipeline, SAM 2 baseline, AuxOL reproduction, SAM 2 online learner, demo, "
                 "documents, IEEE draft", "RRL 4"),
    ("Mar 2027", "Epics 3–4: confidence-aware selection, click corrections, heatmap, NoC@90; full experiments "
                 "on all streams", "RRL 5"),
    ("Apr 2027", "Epic 5: external validation, ablations, dashboard; paper submitted", "RRL 7"),
]


def numbered(cell, items):
    put(cell, "\n".join(f"{i}. {t}" for i, t in enumerate(items, 1)), size=9)


def build_validation_form() -> Path:
    d = Document(str(ROOT / "templates" / "Major_Project_Validation_Form_template.docx"))
    T = d.tables
    a, sup, team, c, tl, rl, _, f = T[:8]
    put(a.cell(0, 1), TITLE, bold=True)
    tick(a.cell(1, 1), "Research-oriented")
    put(a.cell(2, 1), "Medical image analysis: AI-assisted segmentation (computer vision, AI in healthcare)")
    blank("Validation Form A: topic source and minor-project extension (tick the boxes)")
    put(sup.cell(0, 1), f"{GUIDE}, Associate Professor, CINTEL")
    blank("Validation Form A: panel head, faculty advisor and external mentor")
    for i, (s, role) in enumerate(((UTKARSH, "Owner of Epic 2 (SAM 2 online learner)"),
                                   (SRISHTI, "Owner of Epic 1 (baseline and data pipeline)")), 1):
        put(team.cell(i, 1), s)
        put(team.cell(i, 2), REG[s], size=8)
        put(team.cell(i, 4), role, size=9)
    blank("Validation Form B: e-mail IDs and mobile numbers, passport-size photos")

    brief = (ROOT / "docs" / "project_brief.md").read_text(encoding="utf-8")
    abstract = brief.split("## Abstract\n", 1)[1].split("\n## ", 1)[0].strip()
    put(c.cell(1, 2), abstract + " " + results_line(), size=9)
    put(c.cell(2, 2), "Problem: " + PROBLEM[0].split(". ", 1)[1] + "\nResearch vision: clinicians correct "
        "only the outlines the system is unsure about, and every correction makes the next outline better, so "
        "AI segmentation becomes useful in routine practice while the clinician stays in control.", size=9)
    numbered(c.cell(3, 2), GAPS)
    numbered(c.cell(4, 2), KEY_REFS)
    numbered(c.cell(5, 2), BRIDGE)
    numbered(c.cell(6, 2), OBJECTIVES)
    arch = c.cell(7, 2)
    put(arch, "High-level architecture (docs/review1/05_Architecture_Document.docx, Fig. 1):", size=9)
    if HLD.exists():
        arch.add_paragraph().add_run().add_picture(str(HLD), width=Cm(10.5))
    numbered(c.cell(8, 2), METHOD)
    numbered(c.cell(9, 2), OUTCOMES)
    numbered(c.cell(10, 2), NOVELTY)

    for k, (month, plan, target) in enumerate(TIMELINE, 1):
        put(tl.cell(k, 1), month)
        put(tl.cell(k, 2), plan, size=9)
        cell = tl.cell(k, 3)
        put(cell, cell.text.replace("______", target), size=9)
    for p in d.paragraphs:
        if p.text.startswith("Months follow the academic calendar"):
            r = p.add_run(" The template's months were for 2027–2028; the dates above are this batch's.")
            r.italic = True
            r.font.size = p.runs[0].font.size

    cur = rl.cell(0, 1)
    tick(cur, "RRL")
    put(cur, re.sub(r"Evidence: _+", "Evidence: 10_RRL_Declaration.docx (Epics 1–2 implemented and "
        "demonstrated; test cases and result analysis in deliverable 8)", cur.text.replace("RRL ___", "RRL 4")),
        size=10)
    tgt = rl.cell(1, 1)
    tick(tgt, "RRL")
    put(tgt, tgt.text.replace("RRL ___", "RRL 7 (paper submitted)"), size=10)

    put(f.cell(0, 2), "Agile Scrum with three sprints: Sprint 1, 29 Dec 2026 – 9 Jan 2027 (Review 1); Sprint 2 to "
        "Review 2 (about Mar 2027); Sprint 3 to Review 3 (about Apr 2027). Epics, user stories and tasks in MS "
        "Planner (board link: " + TEAM_FILL + "); daily stand-ups in OneNote; review and retrospective at "
        "the end of each sprint; guide meetings twice a week.", size=9)
    blank("Validation Form F11: MS Planner board link")
    put(f.cell(1, 2), "SDG 3, Good Health and Well-being (Target 3.4): more accurate, faster outlining of skin "
        "lesions and colon polyps supports early detection of cancer and reduces premature deaths from "
        "non-communicable diseases. Also SDG 9 (Target 9.5): applying foundation-model AI to clinical work.",
        size=9)
    put(f.cell(2, 2), "Compute: frozen SAM 2 is run once per image and its output cached; only a 17.3M-parameter "
        "U-Net is trained, on a single shared cloud GPU. Energy is " + carbon_line() + ". Responsible practice: "
        "public, de-identified datasets under their licences; no patient data collected; a research prototype, "
        "not for clinical use; every number in our documents comes from logged results.", size=9)
    blank("Validation Form F14: collaboration details (industry / research centre), if any")
    blank("Validation Form F15: publication plan (target conference or journal with indexing, and date)")
    blank("Validation Form G: signatures and dates of students, supervisor and panel head; panel decision")
    d.save(str(OUT_VF))
    return OUT_VF


if __name__ == "__main__":
    print("wrote", build_handbook().relative_to(ROOT))
    print("wrote", build_validation_form().relative_to(ROOT))
    print("\nLeft blank for the team to fill in by hand:")
    for b in BLANKS:
        print(" -", b)
