"""Build deliverable 10 (docs/review1/10_RRL_Declaration.docx) and deliverable 12
(docs/review1/12_Carbon_Log.md).

    python docs/review1/tools/make_rrl_and_carbon.py

The RRL table follows the Research Readiness Level appendix of the Review 1 instructions
(reference/Review1_Instructions_Research.docx). A level is claimed only with evidence for it and every
level below. Evidence cells name files in this repository; numbers are read from results/.
Signatures and dates of signing are left blank for the students and the guide.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from docx import Document

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backlog import SRISHTI, UTKARSH  # noqa: E402
from docx_common import PENDING, ROOT, bullets, clear_body_after, heading, page_numbers, para, table, title_block  # noqa: E402

TEMPLATE = ROOT / "templates" / "Functional_Document_template.docx"   # page set-up and fonts only
OUT_RRL = ROOT / "docs" / "review1" / "10_RRL_Declaration.docx"
OUT_CARBON = ROOT / "docs" / "review1" / "12_Carbon_Log.md"
RES = ROOT / "results"
TITLE = "ClinSAM-Loop: Confidence-Aware Learning from Clinician Feedback for Medical Image Segmentation"


def j(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def rows(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def evidence_numbers() -> dict:
    e = {}
    st = j(RES / "stream" / "clinsam_sam2" / "kvasir" / "summary.json")
    an = j(RES / "analysis" / "summary.json") or {}
    if st:
        a = st["across_seeds"]
        e["stream"] = (f"ClinSAM-Loop on the Kvasir-SEG stream (1,000 images, 3 orders): Dice "
                       f"{a['ours_dice']['mean']:.4f} ± {a['ours_dice']['std']:.4f} vs {a['sambox_dice']['mean']:.4f} "
                       f"for frozen SAM 2 cut to its boxes (gain {a['gain_vs_sambox_dice']['mean']:+.4f})")
        mo = an.get("mean_over_orders", {}).get("clinsam_sam2/kvasir")
        if mo:
            e["stream"] += (f"; per-image gain 95% CI {mo['gain_ci95'][0]:+.4f} to {mo['gain_ci95'][1]:+.4f}, "
                            f"paired Wilcoxon p = {mo['wilcoxon_p']:.1e}")
        ext = next(iter(st.get("external_across_seeds", {}).values()), None)
        if ext:
            e["external"] = (f"Frozen learner on unseen CVC-ClinicDB (62): {ext['ours_dice']['mean']:.4f} vs "
                             f"{ext['sambox_dice']['mean']:.4f} for SAM 2 (reported as a limitation; Epic 5)")
    vs = rows(RES / "stream" / "auxol_repro_samh" / "polyp5" / "vs_table1.csv")
    if vs:
        worst = max(abs(float(r["auxol_dice_diff"])) for r in vs)
        kv = next(r for r in vs if r["part"] == "Kvasir")
        e["repro"] = (f"AuxOL reproduction on frozen SAM-H, 5 PraNet parts (798 images): our implementation within "
                      f"{worst:.2f} Dice points of Table I on every part (Kvasir {float(kv['auxol_dice_ours']):.2f} "
                      f"vs {float(kv['auxol_dice_table1']):.2f})")
        off = sorted((RES / "repro" / "official_auxol").glob("*/SAM_Polyp_dice.csv"))
        if off:
            by: dict = {}
            for r in rows(off[-1]):
                by.setdefault(r["part"], []).append(float(r["final_dice"]))
            t1 = {r["part"]: float(r["auxol_dice_table1"]) for r in vs}
            gap = max(abs(100 * sum(v) / len(v) - t1[p]) for p, v in by.items() if p in t1)
            e["repro"] += (f"; the official AuxOL code, run by us, within {gap:.2f} points "
                           f"(Kvasir {100 * sum(by['Kvasir']) / len(by['Kvasir']):.2f})")
    b = {r["dataset"]: r for r in rows(RES / "baseline" / "sam2_baseline_table.csv")}
    if "kvasir" in b:
        e["baseline"] = (f"SAM 2 baseline: Kvasir-SEG Dice {float(b['kvasir']['dice_mean']):.4f}, CVC-ClinicDB "
                         f"{float(b['pranet_test/CVC-ClinicDB']['dice_mean']):.4f}; ISIC 2018 {PENDING}")
    tc = j(RES / "tests" / "functional_test_cases.json") or []
    pt = j(RES / "tests" / "pytest_summary.json")
    if tc:
        passed = sum(t["status"] in ("Pass", "Pass (see note)") for t in tc)
        e["tests"] = f"{len(tc)} functional test cases, {passed} passed"
        if pt:
            e["tests"] += f"; {pt['tests']} automated tests, {pt['passed']} passed, {pt['failed']} failed"
    return e


def build_rrl() -> Path:
    ev = evidence_numbers()
    doc = Document(str(TEMPLATE))
    clear_body_after(doc, keep=0)
    para(doc, "Research Readiness Level Declaration", size=20, bold=True, align="center", after=4)
    title_block(doc, [
        (TITLE, 13, True),
        ("Deliverable 10 · Review 1 (9 January 2027) · End of Sprint 1", 12, False),
        (f"{UTKARSH} (RA2311047010079) · {SRISHTI} (RA2311047010102)", 12, False),
        ("Guide: Dr. M. S. Abirami, Associate Professor, Department of Computational Intelligence", 12, False),
        ("SRM Institute of Science and Technology, Kattankulathur · Version 1.0, 2 January 2027", 11, False),
    ])
    page_numbers(doc, "ClinSAM-Loop · RRL Declaration · v1.0")

    heading(doc, "1. Declaration")
    para(doc, "We declare that the project is at **RRL 4 – Preliminary Experiments** at the end of Sprint 1. "
              "Following the Review 1 instructions, a level is claimed only when the evidence for it and for "
              "every level below it has been shown. The evidence for RRL 1 to RRL 4 is listed in Section 2; "
              "every file named there is in the project repository, and every number comes from the results/ "
              "folder produced by our code.", align="justify")
    table(doc, ["Item", "Value"], [
        ["Current level", "**RRL 4 – Preliminary Experiments**"],
        ["Review 1 target", "RRL 3–4 (Methodology Design → Preliminary Experiments)"],
        ["Levels shown at Review 0", "RRL 1 and RRL 2"],
        ["Epics implemented in Sprint 1", f"Epic 1 – Baseline and data pipeline ({SRISHTI}); "
                                          f"Epic 2 – SAM 2 online learner ({UTKARSH})"],
        ["Next level (RRL 5) expected at", "Review 2"],
    ], widths=[5, 11], caption="Table 1. Summary")

    heading(doc, "2. Evidence for Each Level")
    table(doc, ["Level", "What must be shown", "Our evidence", "Status"], [
        ["RRL 1\nProblem Identification",
         "Research problem identified; literature survey of 15–20 relevant papers from indexed journals or "
         "conferences",
         "Review 0 presentation (problem, survey); 20 references in docs/project_brief.md, including the base "
         "paper AuxOL (IEEE TMI 2025)", "Shown at Review 0"],
        ["RRL 2\nGap and Hypothesis",
         "Problem statement, measurable objectives and a gap analysis table",
         "Review 0 gap table and five measurable objectives (Dice targets, ≥ 80% of poor masks flagged, ≥ 20% "
         "fewer clicks, ≤ 5-point external drop), kept in docs/project_brief.md", "Shown at Review 0"],
        ["RRL 3\nMethodology Design",
         "Objectives as epics with user stories; architecture document (HLD and LLD); functional document; "
         "experimental plan",
         "01_epics_backlog.xlsx and planner_import.csv (5 epics, 30 user stories with acceptance criteria and "
         "MoSCoW); 03_sprint_plan.xlsx (Sprints 1–3); 05_Architecture_Document.docx (HLD, LLD, 8 diagrams with "
         "legends, alternatives compared); 06_Functional_Document.docx (every module as input → processing → "
         "output); experimental plan in docs/reproduction_plan.md and Table 2 of 08_Result_Analysis.docx "
         "(datasets, baselines, metrics, protocol)", "Met"],
        ["RRL 4\nPreliminary Experiments",
         "One or two epics implemented and demonstrated; early results; test cases with result analysis",
         "Epics 1 and 2 implemented (src/clinsam/, scripts/, notebooks/colab_run.ipynb) and run on a Colab T4; "
         "demonstration with app/demo.py at the review; early results in results/ (Section 3); "
         "08_Functional_Test_Cases.xlsx and 08_Result_Analysis.docx", "Met"],
    ], widths=[2.8, 4.2, 7.0, 2.0], size=9, caption="Table 2. Evidence by level (RRL appendix of the Review 1 "
                                                         "instructions)")

    heading(doc, "3. Preliminary Results Supporting RRL 4")
    items = [ev[k] for k in ("repro", "baseline", "stream", "external", "tests") if k in ev]
    bullets(doc, [i + "." for i in items] or [PENDING], size=11)
    para(doc, "Sources: results/stream/, results/baseline/, results/repro/, results/analysis/summary.json and "
              "results/tests/.", size=9, italic=True)

    heading(doc, "4. Why a Higher Level Is Not Claimed")
    para(doc, "RRL 5 (Full Experimentation) requires complete experiments on the full datasets, with complete "
              "result tables, logs and graphs. It is not claimed, because:", align="justify")
    bullets(doc, [
        f"the ISIC 2018 stream (validation + test, 1,100 images) has not been run yet: {PENDING};",
        "PH2 (optional external test for ISIC) has not been prepared;",
        "Epics 3–5 (confidence-aware selection, imperfect feedback, validation and dashboard) are planned for "
        "Sprints 2 and 3;",
        "the reproduction used one stream order, as the official AuxOL code does.",
    ], size=11)
    para(doc, "RRL 6 (Validation) needs comparison with the state of the art and statistical tests or ablation "
              "studies. Sprint 1 already includes a paired statistical test and a comparison with the published "
              "AuxOL table, but these cover only Epics 1 and 2 on polyp data, so RRL 6 is not claimed either.",
         align="justify")

    heading(doc, "5. Open Items Before the Review")
    bullets(doc, [
        "Run the demo (app/demo.py) once on the real data and rehearse it.",
        "Daily stand-ups in OneNote and the MS Planner board are kept by the students themselves.",
        "Project Validation Form to be signed by the guide.",
    ], size=11)

    heading(doc, "6. Signatures")
    table(doc, ["Name", "Role", "Signature", "Date"], [
        [UTKARSH + " (RA2311047010079)", "Student, owner of Epic 2", "", ""],
        [SRISHTI + " (RA2311047010102)", "Student, owner of Epic 1", "", ""],
        ["Dr. M. S. Abirami", "Guide, Associate Professor, CINTEL", "", ""],
    ], widths=[5.2, 5.0, 3.6, 2.2], caption="Table 3. Declaration signed by")

    OUT_RRL.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_RRL))
    return OUT_RRL


def build_carbon() -> Path:
    em = rows(RES / "emissions.csv")
    label = {"cache_sam2": "SAM 2 cache: Kvasir-SEG + CVC-ClinicDB (1,062 images)",
             "clinsam_sam2_kvasir": "ClinSAM-Loop stream: Kvasir-SEG, 3 orders + external test",
             "cache_auxol_repro_samh": "SAM-H cache: 5 PraNet parts (798 images)",
             "auxol_repro_samh_polyp5": "Our AuxOL on SAM-H: 5-part stream",
             "auxol_repro_samh_kvasir_only": "Our AuxOL on SAM-H: Kvasir alone"}

    def name(p):
        return next((v for k, v in label.items() if p.startswith(k)), p)

    lines = ["# Deliverable 12: sustainability set-up and carbon log", "",
             "Generated by `docs/review1/tools/make_rrl_and_carbon.py` from `results/emissions.csv`. Do not edit by "
             "hand.", ""]
    if not em:
        lines += [PENDING]
    else:
        x = em[0]
        kwh = sum(float(r["energy_consumed"]) for r in em)
        co2 = sum(float(r["emissions"]) for r in em)
        mins = sum(float(r["duration"]) for r in em) / 60
        gpu = sum(float(r["gpu_energy"]) for r in em)
        lines += [
            "## Tool", "",
            f"- **CodeCarbon {x['codecarbon_version']}** (open source). It measures the energy of CPU, GPU and "
            "RAM while a run is in progress. It multiplies that energy by the carbon intensity of the local "
            "electricity grid to get kg CO2-eq.",
            "- Installed on Colab from `requirements-gpu.txt` (`codecarbon>=2.3`).",
            "- Wrapped in `src/clinsam/carbon.py`. Every caching run and every stream calls it and appends one row "
            "to `results/emissions.csv`. If CodeCarbon is missing, the run still works and prints a warning "
            "(tested: `test_carbon_without_codecarbon_warns_and_runs`, `test_carbon_with_codecarbon`).",
            "- **To confirm with the team:** the tool chosen at Review 0. CodeCarbon is assumed here.", "",
            "## Where the runs happened", "",
            f"- Machine: Google Colab, {x['gpu_model']}, {x['cpu_model']}, Python {x['python_version']}.",
            f"- Location CodeCarbon detected: {x['country_name']}, {x['region']}. That is the Google data centre, "
            "not our location, so the grid intensity is the one for that region.",
            f"- Tracking mode: {x['tracking_mode']}; PUE assumed {x['pue']}. Data-centre cooling overhead is not "
            "included, so the totals are a lower bound.", "",
            "## Log of the Sprint 1 runs", "",
            "| # | Run | Finished (UTC) | Duration (min) | GPU energy (kWh) | Total energy (kWh) | CO2-eq (kg) |",
            "|---|---|---|---|---|---|---|",
        ]
        for i, r in enumerate(em, 1):
            lines.append(f"| {i} | {name(r['project_name'])} | {r['timestamp'].replace('T', ' ')} | "
                         f"{float(r['duration']) / 60:.1f} | {float(r['gpu_energy']):.4f} | "
                         f"{float(r['energy_consumed']):.4f} | {float(r['emissions']):.5f} |")
        lines += [f"| | **Total** | | **{mins:.1f}** | **{gpu:.4f}** | **{kwh:.4f}** | **{co2:.5f}** |", "",
                  "## Reading the numbers", "",
                  f"- All Sprint 1 GPU work logged by our wrapper took {mins:.0f} minutes and used {kwh:.4f} kWh. "
                  f"The GPU accounts for {100 * gpu / kwh:.0f}% of it.",
                  f"- Implied grid intensity: {co2 / kwh:.3f} kg CO2-eq per kWh (emissions ÷ energy).",
                  "- Caching SAM once per image means a new stream order or an ablation never runs SAM again. It "
                  "only trains the small U-Net and computes the metrics.",
                  "- Not logged: the official AuxOL code (reproduction R1, about 41 minutes on the T4). It runs "
                  "outside our wrapper. Setup, downloads and the CPU test runs are not logged either.", "",
                  "## Test run required for Review 1", "",
                  f"The first logged run is run 1 ({name(em[0]['project_name'])}, {em[0]['timestamp'][:10]}), "
                  f"{float(em[0]['emissions']):.6f} kg CO2-eq. This meets \"one test run of an experiment logged\". "
                  "The baseline measurement is due at Review 2.", ""]
    OUT_CARBON.write_text("\n".join(lines), encoding="utf-8")
    return OUT_CARBON


if __name__ == "__main__":
    print("wrote", build_rrl().relative_to(ROOT))
    print("wrote", build_carbon().relative_to(ROOT))
