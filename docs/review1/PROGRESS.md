# Review 1 progress tracker

Status on 2 Jan 2027. Review 1 is on 9 Jan 2027 (7 days left). Every number below comes from a file in `results/`; the file is named next to it.

## 1. How much of the project is done

| Measure | Done | Total | % | How counted |
|---|---|---|---|---|
| Epics (research objectives) | 2 (E1, E2) | 5 | 40% | E1 and E2 implemented and run on real data; E3–E5 are Sprints 2–3 |
| Backlog user stories | 13 | 28 | 46% | Sprint 1 stories with real results (US1.1–1.6, US2.1–2.7); the 2 "Won't" stories are not counted |
| Sprint 1 stories | 13 | 15 | 87% | Not yet: US1.7 (PH2, optional) and US2.8 (demo not yet run on the real data) |
| Review 1 deliverables | 15 | 15 | 100% (drafted) | 12 deliverables + PPT + Handbook + Validation Form (table in section 3) |

Sprint 1 must show at least 20% of the overall objectives. At 2 of 5 epics and 13 of 28 stories, we are well above that.

**Open gap in Sprint 1 scope:** the ISIC 2018 stream (val + test, 1,100 images). We have the code and config for it, but we haven't run it. Drive has 5.1 GB free and the run needs about 10 GB, and the free Colab GPU quota is running out. If it doesn't run by 9 Jan, say so plainly: Sprint 1 results cover polyps (Kvasir-SEG + CVC-ClinicDB + the PraNet split), and ISIC moves to Sprint 2.

## 2. What we have built

**Code (about 2,400 lines)**
- `src/clinsam/`: data, SAM 2 wrapper, cache, U-Net, AuxOL online learner, metrics, stream, plots, carbon.
- `scripts/`: prepare → cache → baseline → stream.
- 11 configs. 88 CPU tests: 86 pass, 2 skipped (torchvision and Gradio exist only on Colab); `results/tests/`.
- `notebooks/colab_run.ipynb`: one resumable Colab pipeline.
- `app/demo.py`: the Gradio demo.

**Experiments run on a Colab T4 (29 Dec 2026 and 2 Jan 2027)**

| Experiment | Result | File |
|---|---|---|
| SAM 2.1-small baseline, Kvasir-SEG (1,000) | Dice 0.9470 ± 0.0414, IoU 0.9018, HD95 23.16 | `baseline/sam2_baseline_table.csv` |
| SAM 2.1-small baseline, CVC-ClinicDB (62) | Dice 0.9401 ± 0.0350, HD95 11.57 | same |
| ClinSAM-Loop stream, Kvasir-SEG, 3 orders | Dice 0.9567 ± 0.0007 vs 0.9475 for SAM 2 cut to boxes (gain +0.0092 ± 0.0007); HD95 18.69 vs 23.07 | `stream/clinsam_sam2/kvasir/summary.json` |
| Frozen U-Net on unseen CVC-ClinicDB | Dice 0.9359 ± 0.0064 vs 0.9416 for SAM 2 cut to boxes (a drop of 0.0057) | same |
| SAM-H baseline, 5 PraNet parts | matches Table I on CVC-300, ETIS and ClinicDB (within 0.01) | `stream/auxol_repro_samh/polyp5/vs_table1.csv` |
| AuxOL reproduction, our code (R2) | within 0.75 Dice points of Table I on all 5 parts | same |
| AuxOL reproduction, official code (R1) | within 0.21 Dice points of Table I on all 5 parts | `repro/official_auxol/*/log.txt` |
| CodeCarbon, all 5 GPU runs | 0.1051 kWh, 0.01740 kg CO2-eq | `emissions.csv` |

**AuxOL reproduction, Dice %** (Table I = the base paper's numbers)

| Part | SAM-H ours | SAM-H Table I | AuxOL, official code | AuxOL, our code | AuxOL Table I |
|---|---|---|---|---|---|
| CVC-ClinicDB | 92.33 | 92.34 | 92.67 | 92.75 | 92.67 |
| CVC-ColonDB | 90.61 | 89.88 | 93.52 | 93.55 | 93.73 |
| ETIS | 92.63 | 92.63 | 94.84 | 94.83 | 94.74 |
| Kvasir | 91.67 | 90.34 | 92.96 | 93.75 | 93.00 |
| CVC-300 | 93.04 | 93.04 | 95.58 | 95.43 | 95.78 |

The official code needed a one-line NumPy compatibility fix to run on Colab. The fix gives the same result and is saved in `repro/official_auxol/*/patch.txt`. Nothing else was changed.

## 3. Review 1 deliverables checklist

| # | Deliverable | Status | Who / what's left |
|---|---|---|---|
| 1–2 | Epics + product backlog (`01_epics_backlog.xlsx`, `planner_import.csv`) | ✅ Done | Enter the tasks in MS Planner (manual or Power Automate) |
| 3 | Sprint 1 plan (`03_sprint_plan.xlsx`) | ✅ Done | Update story statuses now that results exist |
| 4 | Daily scrum reports | 🟡 Template only | **Students write the OneNote stand-ups themselves**, one per working day |
| 5 | Architecture document | ✅ Done (15 pages) | Fill its baseline table from `results/` |
| 6 | Functional document | ✅ Done (11 pages) | Fill its results table from `results/` |
| 7 | Implementation + demo | 🟡 Code done, results in | Run `app/demo.py` once on the real data and rehearse |
| 8 | Functional test cases + result analysis (`08_Functional_Test_Cases.xlsx`, `08_Result_Analysis.docx`) | ✅ Done | 39 test cases: 35 pass (4 with a note), 1 partial, 3 not run (ISIC, live demo, PH2) |
| 9 | Sprint retrospective (`09_Sprint_Retrospective.xlsx`) | ✅ Drafted | From the sprint record; the team adds its own row on teamwork |
| 10 | RRL declaration (`10_RRL_Declaration.docx`) | ✅ Done | RRL 4 claimed with evidence for 1–4; signatures blank |
| 11 | Research article draft (`11_Research_Article_Draft.docx`, `article/clinsam_loop.tex`) | ✅ Drafted | 5 pages, IEEE two-column; 22 references; ISIC marked PENDING; author order and venue for the team to confirm |
| 12 | Sustainability (`emissions.csv` + `12_Carbon_Log.md`) | ✅ Done | 5 runs, 0.1051 kWh, 0.01740 kg CO2-eq; confirm the Review 0 tool |
| – | Review PPT (`Review1_PPT.pptx`) | ✅ Drafted | 19 slides, Review 0 style, presenter on each slide, speaker notes; rehearse |
| – | Project Handbook (`Project_Handbook.docx`) | 🟡 Drafted | Phones, e-mails and the meeting record left blank: fill in by hand, don't commit that copy |
| – | Project Validation Form (`Major_Project_Validation_Form.docx`) | 🟡 Drafted | A–F filled; contacts, photos, publication target, signatures blank; the guide signs |

**RRL claim: RRL 4 (preliminary experiments).**
- RRL 3 evidence: epics with user stories, the architecture and functional documents, and the experimental plan.
- RRL 4 evidence: Epics 1 and 2 implemented and run, early results above, and test cases still to write (deliverable 8).

## 4. The blocks to show at Review 1

1. **The reproduction table (Srishti, Epic 1).** Our numbers next to the paper's, on 798 images. Both the official code and our own code land within a point of Table I. This shows we understood the base paper well enough to rebuild it, which is the strongest RRL 4 evidence we have.
2. **The running-Dice curve (Utkarsh, Epic 2).** Plot: `stream/clinsam_sam2/kvasir/running_dice.png`.
   - The ClinSAM-Loop line climbs above frozen SAM 2 within the first ~100 images and stays there for all 1,000.
   - The band for the 3 stream orders is almost invisible: std 0.0007.
   - Message: the model learns online from each correction, with no retraining.
3. **Alpha over time.** Plot: `stream/clinsam_sam2/kvasir/alpha.png`. Alpha starts at 1 (trust SAM 2 fully) and falls to about 0.1–0.3 by image 300 as the U-Net proves itself (seed 0). It's a simple picture of "the system learns when to trust itself".
4. **Live demo.** Pick an image and draw a box, then show SAM 2's outline against ours and their Dice. Then replay the stream and watch the curve rise.
5. **Honest findings as the bridge to Sprint 2.**
   - On the unseen CVC-ClinicDB, the frozen U-Net is slightly worse than SAM 2 (−0.0057 Dice).
   - On Kvasir alone (100 images), our AuxOL scores 92.32 against the paper's 93.0.
   - What this tells us: online learning helps in-domain, but it needs enough images and doesn't transfer for free.
   - That motivates E3 (pick which cases to check) and E5 (external validation). Panels reward this kind of analysis.
6. **Engineering quality.**
   - SAM runs once and its logits are cached, so every experiment repeats in minutes.
   - The pipeline is resumable and survived two Colab disconnects.
   - 88 automated tests and 39 functional test cases, and the whole run is one Colab notebook.
   - We documented the paper-vs-code differences of AuxOL and fixed a bug that stopped the official code running.
7. **Sustainability.** All Sprint 1 GPU work used 0.105 kWh (0.0174 kg CO2-eq), as measured by CodeCarbon.
8. **Architecture.** HLD/LLD plus 6 UML/DFD diagrams with legends, and a style comparison (modular monolith vs microservices, event-driven and serverless).

**Who presents what:**
- **Srishti (E1):** data pipeline, box prompts, the SAM 2 and SAM-H baselines, the reproduction table.
- **Utkarsh (E2):** the U-Net, fusion and adaptive alpha, the online batch, the prequential protocol, the running-Dice and alpha plots, the demo.

## 5. Plan for the last 7 days (suggested)

| When | What |
|---|---|
| 3 Jan | Fill the [PENDING] numbers in docs 5–6 and update the backlog statuses; run the demo once on real data |
| 3–4 Jan | Deliverable 10 (RRL), 12 (carbon log); deliverable 8 is done |
| 4–6 Jan | Deliverable 11 (IEEE article draft), PPT |
| 5–6 Jan | Handbook, Validation Form (guide's signature), retrospective (team writes its reflections) |
| Any day a GPU is free | ISIC stream (needs ~5 GB more Drive space first) |
| 7–8 Jan | Rehearse: 20 minutes, each person's own part, panel questions from `docs/learn/` |
| Every working day | OneNote stand-up (students), Planner updated |
