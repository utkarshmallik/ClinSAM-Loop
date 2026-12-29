"""Single source for the epics, user stories, Sprint 1 tasks and release plan.

Used by make_planning.py (xlsx, Planner CSV) and make_functional_doc.py (user stories).
Statuses are factual as of 29 Dec 2026: "Done" only where the code is in git and its CPU tests pass;
nothing has run on the real datasets yet. Update the statuses here, not in the generated files.
"""

from __future__ import annotations

SRISHTI = "Srishti Mishra"
UTKARSH = "Utkarsh Mallik"
BOTH = f"{UTKARSH}; {SRISHTI}"

SPRINT1 = ("29 Dec 2026", "9 Jan 2027")

EPICS = [
    {"id": "E1", "name": "Baseline and data pipeline", "owner": SRISHTI, "sprint": "Sprint 1",
     "objective": "Reproduce AuxOL with frozen SAM-H on the PraNet polyp test split (target: Kvasir Dice within "
                  "about 1 point of Table I SAM-H + AuxOL = 93.00; SAM-H alone 90.34). Build the frozen SAM 2 "
                  "baseline on Kvasir-SEG, CVC-ClinicDB (62-image PraNet subset) and ISIC 2018 val + test.",
     "measure": "Dice, IoU, HD, HD95 (mean ± std); Kvasir Dice vs Table I",
     "fallback": "If the reproduction has not run by 9 Jan 2027, Epic 1 is reported as the SAM 2 baseline only "
                 "and the reproduction moves to Sprint 2."},
    {"id": "E2", "name": "SAM 2 online learner", "owner": UTKARSH, "sprint": "Sprint 1",
     "objective": "Frozen SAM 2 + auxiliary U-Net with adaptive logit fusion and an online batch, learning from "
                  "each correction and improving over frozen SAM 2 under the prequential protocol.",
     "measure": "Running and final Dice vs SAM 2 cut to its boxes, 3 stream orders (mean ± std); external-test Dice",
     "fallback": ""},
    {"id": "E3", "name": "Confidence-aware case selection", "owner": "To be assigned at Sprint 2 planning",
     "sprint": "Sprint 2",
     "objective": "Flag at least 80% of poor masks (Dice < 0.85) using a confidence score alone (no ground truth), "
                  "while sending fewer than half of the images for review.",
     "measure": "Recall of poor masks, review rate, slipped-through rate", "fallback": ""},
    {"id": "E4", "name": "Imperfect feedback and clinician effort", "owner": "To be assigned at Sprint 2 planning",
     "sprint": "Sprint 2",
     "objective": "Guide corrections with an uncertainty heatmap and cut correction clicks (NoC@90) by at least 20%; "
                  "learn from imperfect, click-based feedback.",
     "measure": "NoC@90, Dice under noisy corrections", "fallback": ""},
    {"id": "E5", "name": "Validation and dashboard", "owner": "To be assigned at Sprint 3 planning",
     "sprint": "Sprint 3",
     "objective": "Dice drop of 5 points or less on the external tests (PH2, CVC-ClinicDB); a web dashboard where a "
                  "clinician uploads an image, corrects it and watches the model improve; paper submission.",
     "measure": "External-test Dice drop; working dashboard; submitted paper", "fallback": ""},
]

# MoSCoW: Must / Should / Could / Won't (this project)
STORIES = [
    # ---------------- Epic 1
    {"id": "US1.1", "epic": "E1", "moscow": "Must", "sprint": "Sprint 1",
     "story": "As a researcher, I want every dataset converted to one layout (images/ and 0/1 masks/ with matching "
              "names), so that all experiments read data the same way.",
     "ac": ["Kvasir-SEG gives 1,000 pairs; PraNet parts give 62 / 380 / 196 / 100 / 60; ISIC val + test gives 1,100",
            "Masks contain only 0 and 1 (JPEG masks thresholded at 128)",
            "summary.json reports the count, size range and any mismatch as a warning",
            "Unit tests pass on synthetic data"],
     "traces": "Objective 1; Datasets", "status": "Code done (CPU-tested); real data pending on Colab"},
    {"id": "US1.2", "epic": "E1", "moscow": "Must", "sprint": "Sprint 1",
     "story": "As a researcher, I want one tight box prompt per lesion (connected component), so that SAM is "
              "prompted the way AuxOL prompts it.",
     "ac": ["One box per 8-connected component of the ground-truth mask",
            "Components smaller than 16 px in width or height are dropped, as in the AuxOL code",
            "Optional box jitter is available for later robustness tests", "Unit tests pass"],
     "traces": "Objective 1; AuxOL settings", "status": "Done (CPU-tested)"},
    {"id": "US1.3", "epic": "E1", "moscow": "Must", "sprint": "Sprint 1",
     "story": "As a researcher, I want frozen SAM 2 (and SAM-H) run once per image with its logits cached on Drive, "
              "so that online-learning experiments are fast and repeatable.",
     "ac": ["One cache file per image with boxes, per-box logit crops and SAM's merged mask",
            "Re-running skips cached images (survives a Colab disconnect)",
            "5-image smoke test runs on a Colab T4 for SAM 2.1-small and SAM-H"],
     "traces": "Objective 1; Constraint: GPU only on Colab", "status": "Code done; smoke test passed on T4 (29 Dec 2026)"},
    {"id": "US1.4", "epic": "E1", "moscow": "Must", "sprint": "Sprint 1",
     "story": "As a researcher, I want the SAM 2 baseline scored with Dice, IoU, HD and HD95, so that I can tell "
              "whether online learning helps.",
     "ac": ["Mean ± std per dataset for Kvasir-SEG, CVC-ClinicDB (62) and ISIC val + test",
            "SAM scored both as a whole mask (as AuxOL) and cut to its boxes",
            "HD and HD95 match MONAI within 1e-4 on test masks",
            "Results written to results/baseline/"],
     "traces": "Objective 1; Metrics", "status": "Code done; results [PENDING]"},
    {"id": "US1.5", "epic": "E1", "moscow": "Should", "sprint": "Sprint 1",
     "story": "As a researcher, I want to reproduce AuxOL Table I with frozen SAM-H on the PraNet split, so that "
              "our implementation is checked against the base paper.",
     "ac": ["R1: the official AuxOL code runs unchanged with its run.sh settings on the 5 PraNet parts",
            "R2: our implementation gives the per-part Dice next to Table I (vs_table1.csv)",
            "Kvasir Dice within about 1 point of 93.00, or the gap is reported with likely causes",
            "If not run by 9 Jan 2027, reported honestly as moved to Sprint 2"],
     "traces": "Objective 1; base paper [1]", "status": "Code ready; runs pending"},
    {"id": "US1.6", "epic": "E1", "moscow": "Must", "sprint": "Sprint 1",
     "story": "As a researcher, I want one Colab notebook that runs every step and resumes after a disconnect, so "
              "that the GPU experiments are reproducible.",
     "ac": ["Steps: install, data, SAM caches, baseline, streams, reproduction, results zip",
            "Data, caches and results kept on Google Drive; finished steps are skipped on re-run",
            "Each step prints the time it took"],
     "traces": "Constraint: Colab", "status": "Done; full run pending"},
    {"id": "US1.7", "epic": "E1", "moscow": "Could", "sprint": "Sprint 1",
     "story": "As a researcher, I want PH2 prepared from the unofficial Kaggle mirror, so that the ISIC stream can "
              "have an external dermoscopy test.",
     "ac": ["Check that the mirror has 200 images of 768 × 560 with lesion masks",
            "Every PH2 result is labelled as coming from the unofficial mirror"],
     "traces": "Objective 5 (early)", "status": "Code done; optional"},
    # ---------------- Epic 2
    {"id": "US2.1", "epic": "E2", "moscow": "Must", "sprint": "Sprint 1",
     "story": "As a researcher, I want an auxiliary U-Net that takes the box crop plus SAM's mask, so that a small "
              "model can learn what SAM gets wrong.",
     "ac": ["U-Net of about 17.3M parameters (as AuxOL), 4 input channels, 128 × 128 crops",
            "SAM's mask binarised at 0.5 as the 4th channel (paper option: probability map)",
            "Unit tests check size and output shape"],
     "traces": "Objective 2; AuxOL code", "status": "Done (CPU-tested)"},
    {"id": "US2.2", "epic": "E2", "moscow": "Must", "sprint": "Sprint 1",
     "story": "As a researcher, I want SAM's and the U-Net's logits fused with an adaptive weight alpha, so that the "
              "system leans on whichever model is doing better.",
     "ac": ["Fusion y = sigmoid(alpha·s + (1 − alpha)·u)",
            "After each correction, alpha is grid-searched in [0, 1] (step 0.05) for the best Dice",
            "The next box uses the mean of the last K = 5 best alphas; SAM alone for the first 5",
            "Unit tests check the schedule"],
     "traces": "Objective 2", "status": "Done (CPU-tested)"},
    {"id": "US2.3", "epic": "E2", "moscow": "Must", "sprint": "Sprint 1",
     "story": "As a researcher, I want an online batch of the last 32 corrected crops with one AdamW step per box, "
              "so that the U-Net learns from corrections without forgetting the recent past.",
     "ac": ["Batch k = 32, oldest-out (FIFO) as in the AuxOL code; lowest-loss replacement as an option",
            "Loss as in the AuxOL code (structure loss), including its unweighted-BCE behaviour",
            "AdamW, lr 5e-4, weight decay 5e-4", "A test shows the loss falls when learning"],
     "traces": "Objective 2; AuxOL code", "status": "Done (CPU-tested)"},
    {"id": "US2.4", "epic": "E2", "moscow": "Must", "sprint": "Sprint 1",
     "story": "As a researcher, I want each image scored before the model learns from it, over 3 stream orders, so "
              "that the reported gain is fair and not a lucky ordering.",
     "ac": ["A test proves the prediction for an image does not depend on its own correction",
            "Seeds 0, 1, 2; mean ± std over orders",
            "Gains measured against SAM 2 cut to its boxes (equal to our output at alpha = 1)",
            "A stream cut off by a disconnect resumes at the first unfinished seed"],
     "traces": "Objective 2; Evaluation protocol", "status": "Code done; results [PENDING]"},
    {"id": "US2.5", "epic": "E2", "moscow": "Must", "sprint": "Sprint 1",
     "story": "As a researcher, I want the U-Net frozen after the stream and tested on an unseen dataset, so that I "
              "know whether what it learned transfers.",
     "ac": ["Kvasir stream → CVC-ClinicDB (62 images) external test; no updates, alpha fixed",
            "Dice of SAM 2 alone and ours reported for the external set"],
     "traces": "Objective 2 / 5", "status": "Code done; results [PENDING]"},
    {"id": "US2.6", "epic": "E2", "moscow": "Should", "sprint": "Sprint 1",
     "story": "As a researcher, I want plots of running Dice, alpha over time and example outlines, so that I can "
              "show how the learner behaves.",
     "ac": ["Every plot has a legend", "Examples show the biggest gains and the biggest loss"],
     "traces": "Review 1 deliverable 7", "status": "Code done; figures [PENDING]"},
    {"id": "US2.7", "epic": "E2", "moscow": "Should", "sprint": "Sprint 1",
     "story": "As a researcher, I want the energy and CO2 of every GPU run logged, so that the project reports its "
              "carbon cost.",
     "ac": ["CodeCarbon writes one row per caching run and per stream to results/emissions.csv",
            "Runs still work, with a warning, if CodeCarbon is missing",
            "At least one logged run on Colab"],
     "traces": "Review 1 deliverable 12", "status": "Code done; one smoke run logged on Colab (not in results/ yet)"},
    {"id": "US2.8", "epic": "E2", "moscow": "Should", "sprint": "Sprint 1",
     "story": "As a researcher, I want a demo that segments a chosen image and replays a stream, so that the panel "
              "can see the method working.",
     "ac": ["Shows SAM 2 and ClinSAM-Loop outlines with their Dice for a dataset image or an upload with a box",
            "Replays running Dice and alpha of a finished stream", "Runs on Colab with a public link"],
     "traces": "Review 1 deliverable 7", "status": "Code done (logic tested); live run pending"},
    {"id": "US2.9", "epic": "E2", "moscow": "Could", "sprint": "Sprint 2",
     "story": "As a researcher, I want the paper-text AuxOL variant as a config, so that I can run it as an "
              "ablation against the code variant.",
     "ac": ["Lowest-loss replacement, Dice + BCE loss, 256 crops, probability channel selectable by config",
            "Same stream outputs as the main run"],
     "traces": "Design alternatives", "status": "Config ready; run in Sprint 2"},
    # ---------------- Epic 3
    {"id": "US3.1", "epic": "E3", "moscow": "Must", "sprint": "Sprint 2",
     "story": "As a researcher, I want a confidence score from the agreement between SAM 2 and the U-Net, so that "
              "uncertain cases are found without ground truth.",
     "ac": ["Confidence = Dice(SAM 2 outline, U-Net outline), computed before any correction",
            "The ground truth is never used to compute it (code review + test)"],
     "traces": "Objective 3; Gap 1", "status": "Planned"},
    {"id": "US3.2", "epic": "E3", "moscow": "Must", "sprint": "Sprint 2",
     "story": "As a researcher, I want only low-confidence images sent for correction, so that the clinician "
              "reviews fewer images.",
     "ac": ["Flags at least 80% of masks with Dice < 0.85", "Review rate below 50% of images",
            "Threshold starts at 0.85 and is reported"],
     "traces": "Objective 3", "status": "Planned"},
    {"id": "US3.3", "epic": "E3", "moscow": "Should", "sprint": "Sprint 2",
     "story": "As a researcher, I want review rate and slipped-through rate tracked along the stream, so that I can "
              "show the cold start and how the workload falls.",
     "ac": ["Both rates plotted against image index", "Compared with AuxOL's ground-truth-Dice selection"],
     "traces": "Objective 3; Gap 4", "status": "Planned"},
    {"id": "US3.4", "epic": "E3", "moscow": "Could", "sprint": "Sprint 2",
     "story": "As a researcher, I want a threshold sweep, so that the trade-off between review rate and missed "
              "poor masks is visible.",
     "ac": ["Curve of recall vs review rate over thresholds"], "traces": "Objective 3", "status": "Planned"},
    # ---------------- Epic 4
    {"id": "US4.1", "epic": "E4", "moscow": "Must", "sprint": "Sprint 2",
     "story": "As a researcher, I want simulated click corrections instead of full masks, so that feedback looks "
              "like what a clinician actually gives.",
     "ac": ["Clicks placed on the largest error regions, as in interactive-segmentation practice [9]",
            "Number of clicks per image recorded"], "traces": "Objective 4; Gap 2", "status": "Planned"},
    {"id": "US4.2", "epic": "E4", "moscow": "Must", "sprint": "Sprint 2",
     "story": "As a researcher, I want online updates that tolerate imperfect corrections, so that noisy feedback "
              "does not damage the learner.",
     "ac": ["Noise-aware weighting of samples (in the spirit of [15])",
            "Tested with 5% and 10% erosion/dilation as in AuxOL Sec. IV-E"],
     "traces": "Objective 4; Gap 2", "status": "Planned"},
    {"id": "US4.3", "epic": "E4", "moscow": "Must", "sprint": "Sprint 2",
     "story": "As a researcher, I want an uncertainty heatmap from model disagreement, so that the clinician sees "
              "where to correct.",
     "ac": ["Heatmap = pixels where SAM 2 and the U-Net disagree, shown over the image"],
     "traces": "Objective 4; Gap 3", "status": "Planned"},
    {"id": "US4.4", "epic": "E4", "moscow": "Must", "sprint": "Sprint 2",
     "story": "As a researcher, I want NoC@90 measured with and without the heatmap, so that clinician effort is "
              "quantified.",
     "ac": ["NoC@90 = clicks needed to reach 90% Dice", "Target: at least 20% fewer clicks"],
     "traces": "Objective 4; Gap 4", "status": "Planned"},
    # ---------------- Epic 5
    {"id": "US5.1", "epic": "E5", "moscow": "Must", "sprint": "Sprint 3",
     "story": "As a researcher, I want the final model validated on PH2 and CVC-ClinicDB, so that generalisation is "
              "shown on data it never saw.",
     "ac": ["Dice drop of 5 points or less vs the in-domain stream", "PH2 results labelled as from the mirror"],
     "traces": "Objective 5; Gap 5", "status": "Planned"},
    {"id": "US5.2", "epic": "E5", "moscow": "Must", "sprint": "Sprint 3",
     "story": "As a clinician user, I want a web dashboard to upload an image, correct the outline with clicks and "
              "see the model improve, so that the method is usable outside a notebook.",
     "ac": ["Upload, box, correct, learn and history views work end to end",
            "Runs on Colab or a local GPU with a shareable link"],
     "traces": "Objective 5", "status": "Planned"},
    {"id": "US5.3", "epic": "E5", "moscow": "Should", "sprint": "Sprint 3",
     "story": "As a researcher, I want ablations (paper vs code settings, resize quirk, ImageNet encoder), so that "
              "the design choices are justified.",
     "ac": ["Each ablation run over the same 3 stream orders", "Table of Dice differences with std"],
     "traces": "Design alternatives", "status": "Planned"},
    {"id": "US5.4", "epic": "E5", "moscow": "Must", "sprint": "Sprint 3",
     "story": "As a researcher, I want the full paper written and submitted, so that the work is published.",
     "ac": ["IEEE-format paper with all results from results/", "Venue agreed with the guide"],
     "traces": "Validation Form: publication plan", "status": "Planned"},
    {"id": "US5.5", "epic": "E5", "moscow": "Won't", "sprint": "Not in this project",
     "story": "As a researcher, I would like a study with real clinicians in a hospital, so that real effort savings "
              "are measured.",
     "ac": ["Out of scope: needs ethics approval and clinical partners; simulated clinicians are used instead"],
     "traces": "Scope", "status": "Won't (this project)"},
    {"id": "US5.6", "epic": "E5", "moscow": "Won't", "sprint": "Not in this project",
     "story": "As a researcher, I would like 3D volumes (CT/MRI), so that the method covers more modalities.",
     "ac": ["Out of scope: Sprint 1–3 cover 2D dermoscopy and endoscopy only"],
     "traces": "Scope", "status": "Won't (this project)"},
]

# Sprint 1 tasks. Status: Completed / In progress / Not started. Dates are planned start/due.
# Code tasks are "Completed" because the code is in git (commits on 29 Dec 2026) and its CPU tests pass.
TASKS = [
    # Epic 1 - Srishti
    ("T1.1", "US1.1", "Verify official dataset sources and licences; write dataset configs", SRISHTI, "29 Dec 2026", "29 Dec 2026", "Completed", "configs/datasets/, README"),
    ("T1.2", "US1.1", "Implement prepare_data (layout, mask binarising, summary) with tests", SRISHTI, "29 Dec 2026", "29 Dec 2026", "Completed", "src/clinsam/prepare.py, tests/test_data.py"),
    ("T1.3", "US1.2", "Box prompts from connected components, 16 px rule, jitter, with tests", SRISHTI, "29 Dec 2026", "29 Dec 2026", "Completed", "src/clinsam/data.py"),
    ("T1.4", "US1.3", "SAM 2 / SAM-H wrapper and resumable logits cache", SRISHTI, "29 Dec 2026", "29 Dec 2026", "Completed", "src/clinsam/sam2_wrapper.py, cache.py"),
    ("T1.5", "US1.4", "Metrics (Dice, IoU, HD, HD95) with MONAI cross-check", SRISHTI, "29 Dec 2026", "29 Dec 2026", "Completed", "src/clinsam/metrics.py"),
    ("T1.6", "US1.4", "Baseline scoring script (whole mask and cut to boxes)", SRISHTI, "29 Dec 2026", "29 Dec 2026", "Completed", "scripts/run_baseline.py"),
    ("T1.7", "US1.6", "Colab notebook and 5-image smoke test on a T4", SRISHTI, "29 Dec 2026", "29 Dec 2026", "Completed", "notebooks/colab_run.ipynb"),
    ("T1.8", "US1.1", "Prepare Kvasir-SEG and the PraNet TestDataset on Drive (notebook steps 4-6)", SRISHTI, "30 Dec 2026", "30 Dec 2026", "Not started", "results/data/"),
    ("T1.9", "US1.4", "SAM 2 cache + baseline on Kvasir and CVC-ClinicDB (steps 7-8)", SRISHTI, "30 Dec 2026", "31 Dec 2026", "Not started", "results/baseline/"),
    ("T1.10", "US1.5", "SAM-H cache + baseline; our reproduction R2/R3 (steps 10-11)", SRISHTI, "31 Dec 2026", "2 Jan 2027", "Not started", "results/stream/auxol_repro_samh/"),
    ("T1.11", "US1.5", "Official AuxOL code R1 (step 12); compare with Table I", SRISHTI, "2 Jan 2027", "3 Jan 2027", "Not started", "results/repro/official_auxol/"),
    ("T1.12", "US1.4", "ISIC 2018 val + test: prepare, cache, baseline (steps 13, 15, 16)", SRISHTI, "4 Jan 2027", "5 Jan 2027", "Not started", "results/baseline/"),
    ("T1.13", "US1.7", "Optional: PH2 from the Kaggle mirror (step 14)", SRISHTI, "5 Jan 2027", "5 Jan 2027", "Not started", "results/data/ph2*.json"),
    ("T1.14", "US1.4", "Epic 1 test cases and result analysis (baseline, reproduction)", SRISHTI, "6 Jan 2027", "7 Jan 2027", "Not started", "08_Functional_Test_Cases.xlsx"),
    # Epic 2 - Utkarsh
    ("T2.1", "US2.1", "Auxiliary U-Net (17.3M) with tests", UTKARSH, "29 Dec 2026", "29 Dec 2026", "Completed", "src/clinsam/unet.py"),
    ("T2.2", "US2.2", "Logit fusion and adaptive alpha", UTKARSH, "29 Dec 2026", "29 Dec 2026", "Completed", "src/clinsam/auxol.py"),
    ("T2.3", "US2.3", "Online batch (FIFO / lowest-loss), losses incl. official-code quirks, AdamW", UTKARSH, "29 Dec 2026", "29 Dec 2026", "Completed", "src/clinsam/auxol.py"),
    ("T2.4", "US2.4", "Prequential stream runner: seeds, external test, resume, SAM-in-boxes baseline", UTKARSH, "29 Dec 2026", "29 Dec 2026", "Completed", "src/clinsam/stream.py, scripts/run_stream.py"),
    ("T2.5", "US2.6", "Plots with legends; CodeCarbon wrapper", UTKARSH, "29 Dec 2026", "29 Dec 2026", "Completed", "src/clinsam/plots.py, carbon.py"),
    ("T2.6", "US2.8", "Gradio demo (segment + stream replay)", UTKARSH, "29 Dec 2026", "29 Dec 2026", "Completed", "app/demo.py"),
    ("T2.7", "US2.4", "Kvasir stream, 3 orders + CVC-ClinicDB external test (step 9)", UTKARSH, "31 Dec 2026", "1 Jan 2027", "Not started", "results/stream/clinsam_sam2/kvasir/"),
    ("T2.8", "US2.4", "ISIC stream, 3 orders (step 17)", UTKARSH, "5 Jan 2027", "6 Jan 2027", "Not started", "results/stream/clinsam_sam2/isic2018/"),
    ("T2.9", "US2.8", "Run the demo on the real Kvasir checkpoint; rehearse it", UTKARSH, "6 Jan 2027", "8 Jan 2027", "Not started", "app/demo.py"),
    ("T2.10", "US2.7", "Carbon log write-up from results/emissions.csv", UTKARSH, "7 Jan 2027", "7 Jan 2027", "Not started", "12_Carbon_Log.md"),
    ("T2.11", "US2.4", "Epic 2 test cases and result analysis (stream, external test)", UTKARSH, "6 Jan 2027", "7 Jan 2027", "Not started", "08_Result_Analysis.docx"),
    # Review deliverables (shared; owner proposal)
    ("D1", "-", "Epics, backlog, Sprint 1 and release plans; set up the Planner board", BOTH, "29 Dec 2026", "30 Dec 2026", "In progress", "01_epics_backlog.xlsx, 03_sprint_plan.xlsx"),
    ("D2", "-", "Daily stand-up in OneNote (every working day, both members)", BOTH, "30 Dec 2026", "9 Jan 2027", "Not started", "OneNote"),
    ("D3", "-", "Architecture document: review the draft and learn the HLD", UTKARSH, "29 Dec 2026", "2 Jan 2027", "In progress", "05_Architecture_Document.docx"),
    ("D4", "-", "Functional document: review the draft", SRISHTI, "29 Dec 2026", "2 Jan 2027", "In progress", "06_Functional_Document.docx"),
    ("D5", "-", "Sprint retrospective", BOTH, "8 Jan 2027", "8 Jan 2027", "Not started", "09_Sprint_Retrospective.xlsx"),
    ("D6", "-", "RRL declaration with evidence", UTKARSH, "8 Jan 2027", "8 Jan 2027", "Not started", "10_RRL_Declaration.docx"),
    ("D7", "-", "Initial research article (IEEE draft)", BOTH, "5 Jan 2027", "8 Jan 2027", "Not started", "11_Research_Article_Draft.docx"),
    ("D8", "-", "Review 1 slides and rehearsal (each presents own epic)", BOTH, "7 Jan 2027", "8 Jan 2027", "Not started", "Review1_PPT.pptx"),
    ("D9", "-", "Project Handbook; Validation Form signed by the guide", SRISHTI, "2 Jan 2027", "8 Jan 2027", "Not started", "Project_Handbook.docx"),
    ("D10", "-", "Guide meetings twice a week (Dr. M. S. Abirami)", BOTH, "30 Dec 2026", "9 Jan 2027", "Not started", "Handbook meeting record"),
    ("D11", "-", "Review 1 presentation and demo", BOTH, "9 Jan 2027", "9 Jan 2027", "Not started", "-"),
]

RELEASES = [
    {"sprint": "Sprint 1", "dates": "29 Dec 2026 – 9 Jan 2027 (Review 1)", "epics": "E1, E2",
     "goal": "Data pipeline, SAM 2 baseline, AuxOL reproduction (SAM-H), SAM 2 online learner with prequential "
             "evaluation, Colab notebook, demo, carbon logging.",
     "release": "R1: baseline + online learner, results on Kvasir-SEG, CVC-ClinicDB (62), ISIC 2018 val + test",
     "exit": "Epics 1–2 demonstrated; results analysed; target RRL 3–4"},
    {"sprint": "Sprint 2", "dates": "11 Jan 2027 – Review 2 (about Mar 2027; date to be confirmed)", "epics": "E3, E4 (+ E1 reproduction if it slipped)",
     "goal": "Confidence score from model agreement, selective review, click-correction simulator, noise-aware "
             "updates, uncertainty heatmap, NoC@90; paper-variant ablation.",
     "release": "R2: confidence-aware, effort-aware ClinSAM-Loop",
     "exit": "≥ 80% of poor masks flagged with review rate < 50%; NoC@90 reduced by ≥ 20%"},
    {"sprint": "Sprint 3", "dates": "After Review 2 – Review 3 (about Apr 2027; date to be confirmed)", "epics": "E5",
     "goal": "External validation (PH2, CVC-ClinicDB), clinician web dashboard, ablations, paper submission.",
     "release": "R3: validated system + dashboard + submitted paper",
     "exit": "External Dice drop ≤ 5 points; dashboard demo; paper submitted"},
]
