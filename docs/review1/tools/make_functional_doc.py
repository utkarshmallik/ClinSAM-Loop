"""Build docs/review1/06_Functional_Document.docx from templates/Functional_Document_template.docx.

    python docs/review1/tools/make_functional_doc.py

Keeps the template's title, removes its label list and the two example documents, and writes the
template's seven sections (Introduction, Product Goal, Demography, Business Processes, Features with
user stories, Authorization Matrix, Assumptions). User stories come from backlog.py, so this document,
the backlog workbook and the Planner CSV always agree. Every module is described as
input → processing → output, matching src/clinsam/. No experimental number is written here.
"""

from __future__ import annotations

import sys
from pathlib import Path

from docx import Document

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backlog import EPICS, SRISHTI, STORIES, UTKARSH  # noqa: E402
from docx_common import (PENDING, ROOT, bullets, clear_body_after, heading, numbered, page_numbers,  # noqa: E402
                         para, table, title_block)

TEMPLATE = ROOT / "templates" / "Functional_Document_template.docx"
OUT = ROOT / "docs" / "review1" / "06_Functional_Document.docx"
TITLE = "ClinSAM-Loop: Confidence-Aware Learning from Clinician Feedback for Medical Image Segmentation"
STORY = {s["id"]: s for s in STORIES}

# Feature -> (name, owner, user stories, description, [(module, input, processing, output), ...])
FEATURES = [
    ("Dataset preparation and box prompts", SRISHTI, ["US1.1", "US1.2", "US1.7"],
     "Converts every dataset (Kvasir-SEG, the PraNet polyp test split, ISIC 2018 val + test and, optionally, "
     "PH2) into one layout and derives the box prompts that SAM receives.",
     [("prepare.py: prepare(), prepare_pranet(); scripts/prepare_data.py",
       "Raw dataset folders on Google Drive; a Spec (image/mask folders and patterns) per dataset",
       "find_pairs() matches each image to its mask by file name; masks are binarised at 128 "
       "(Kvasir masks are JPEG-compressed); images re-saved as lossless PNG; size and count checks",
       "<root>/images/*.png, <root>/masks/*.png (0/1), manifest.csv, summary.json (counts, warnings)"),
      ("data.py: read_image(), read_mask(), binarize_mask(), SegDataset",
       "Prepared folder",
       "Reads RGB images and 0/1 masks matched by name",
       "Sample records; SegDataset.load(i) → (image H×W×3, mask H×W)"),
      ("data.py: boxes_from_mask(), jitter_box()",
       "0/1 mask; min_size = 16 px; optional jitter fraction",
       "One tight box per connected component (8-connectivity); components narrower or shorter than 16 px "
       "are dropped (official AuxOL code); optional box shift (AuxOL Sec. IV-F)",
       "List of boxes (x1, y1, x2, y2), sorted top-to-bottom, left-to-right")]),
    ("Frozen SAM inference and logits cache", SRISHTI, ["US1.3"],
     "Runs the frozen foundation model once per image with the box prompts and stores what the online "
     "learner needs, so every later experiment is fast and repeatable.",
     [("sam2_wrapper.py: SamBoxSegmenter.from_sam2() / from_sam1(), predict_boxes()",
       "RGB image; boxes; model id (facebook/sam2.1-hiera-small) or the SAM-H checkpoint",
       "Box prompt, multimask_output = False; keeps the low-level logits",
       "One BoxPrediction (box, full-size logits, score) per box"),
      ("cache.py: cache_dataset(), save_entry(), load_entry(), box_mask(); scripts/cache_sam.py",
       "SegDataset; SamBoxSegmenter; cache folder on Drive",
       "Skips images already cached; writes each file atomically; records backbone, box rule, timing and "
       "versions in meta.json; CodeCarbon logs the energy of the run",
       "<image>.npz: boxes, image size, scores, merged SAM mask, one float16 logit crop per box")]),
    ("Metrics and SAM baselines", SRISHTI, ["US1.4"],
     "Scores SAM alone on every dataset, as a whole-image mask (comparable with AuxOL Table I) and cut to its "
     "boxes (the reference for every gain of the online learner).",
     [("metrics.py: dice(), iou(), hd(), hd95(), all_metrics(), summarise()",
       "Predicted 0/1 mask and ground-truth 0/1 mask",
       "Dice and IoU with threshold 0.5 and smoothing 1; Hausdorff distance on boundary pixels, clipped to "
       "the image diagonal; 95th-percentile HD",
       "Per-image metrics; mean and sample standard deviation over images"),
      ("baseline.py: evaluate_cached(), write_results(); scripts/run_baseline.py",
       "Prepared dataset; cache folder",
       "Scores SAM's merged mask and SAM cut to its boxes (box_mask) for every image",
       "results/baseline/<backbone>_<dataset>_per_image.csv, _summary.json, <experiment>_table.csv")]),
    ("AuxOL reproduction with SAM-H", SRISHTI, ["US1.5"],
     "Reproduces AuxOL Table I on the PraNet polyp test split with frozen SAM-H, using the official code (R1) "
     "and our implementation (R2: five-part stream; R3: Kvasir only). If it has not run by 9 January 2027, "
     "Epic 1 is reported as the SAM 2 baseline and the reproduction moves to Sprint 2.",
     [("Official AuxOL code (main.py) in the Colab notebook",
       "SAM-H checkpoint; PraNet TestDataset (ClinicDB → ColonDB → ETIS → Kvasir → CVC-300)",
       "The authors' settings (box prompt, 4-channel input, k = 32, deterministic mode)",
       "Per-image Dice and α CSVs and log.txt, copied into results/"),
      ("scripts/run_stream.py with configs/experiments/auxol_repro_samh.yaml",
       "SAM-H logits cache for the five parts",
       "Our learner with the auxol_code preset; compares with Table I",
       "results/stream/…/vs_table1.csv")]),
    ("Online learner (SAM 2 + auxiliary U-Net)", UTKARSH, ["US2.1", "US2.2", "US2.3", "US2.9"],
     "The core of Epic 2. A small U-Net learns from each correction while SAM 2 stays frozen. Their outputs "
     "are fused with a weight α that adapts to how useful the U-Net has become.",
     [("unet.py: UNet, ResNetUNet, build_unet()",
       "4-channel 128×128 crop (RGB + SAM mask binarised at 0.5)",
       "Encoder-decoder with skip connections (bilinear up-sampling); random initialisation",
       "1-channel logit map, 128×128 (17.3M parameters at width 64, as in [1])"),
      ("auxol.py: OnlineLearner.make_input(), make_target()",
       "Image, box, SAM logit crop, ground-truth crop (the simulated correction)",
       "Crop and resize to 128×128 (PIL RGBA resize, as the official code); SAM channel 0/255; "
       "target thresholded at 0.5",
       "Input tensor 4×128×128 and target 1×128×128"),
      ("auxol.py: OnlineLearner._learn()",
       "Online batch of up to 32 (input, target) pairs",
       "When full, drop the oldest pair (FIFO); forward pass; keep the current crop's output u before the "
       "step; loss = BCE + weighted IoU (structure_loss of the code); one AdamW step (lr 5e-4, wd 5e-4)",
       "Updated U-Net weights; u for the current box; batch loss"),
      ("auxol.py: _best_alpha(), current_alpha(), process()",
       "SAM logits s, U-Net logits u, correction",
       "Grid search α ∈ {0, 0.05, …, 1} for the best soft Dice; prediction uses the mean of the 5 previous "
       "best α (α = 1 for the first 5 boxes); fused = σ(α·s + (1−α)·u) > 0.5; crops pasted back, union "
       "over boxes",
       "Full-size fused mask, U-Net mask, α used for each box"),
      ("auxol.py: LearnerConfig, PRESETS, resolve_learner()",
       "learner: auxol_code (default) or auxol_paper, plus overrides from YAML",
       "Builds the settings object",
       "LearnerConfig (crop size, 4th channel, loss, replacement rule, optimiser, α settings)")]),
    ("Prequential stream and external test", UTKARSH, ["US2.4", "US2.5"],
     "Runs the online learner over a stream of images. Each image is scored before the learner learns from "
     "it. The stream is repeated for 3 random orders, and then the frozen U-Net is tested on an unseen dataset.",
     [("stream.py: check_cache(), build_order()",
       "Sources (dataset + cache); mode; seed (0, 1, 2); optional limit",
       "Checks that every image used is cached; builds the image order",
       "List of (source, image) pairs"),
      ("stream.py: run_stream()",
       "OnlineLearner; sources; order",
       "For each image: load the image, mask and cache entry → process(learn = True) → score SAM, SAM in "
       "boxes and ours against the ground truth → gain over SAM in boxes; prints the running Dice every "
       "100 images",
       "Per-image rows (metrics, α, number of boxes, loss) and packed masks"),
      ("stream.py: evaluate_frozen(), summarise_run(), across_seeds(); scripts/run_stream.py",
       "Learner after the stream; external dataset (e.g. the 62 CVC-ClinicDB images)",
       "No learning, α fixed; mean ± std per dataset and over the 3 seeds; resumes finished seeds after a "
       "disconnect",
       "results/stream/<experiment>/<stream>/: per-image CSVs, seedN_summary.json, summary.json; "
       "U-Net checkpoint")]),
    ("Reporting, plots and energy logging", UTKARSH, ["US2.6", "US2.7"],
     "Turns the stream results into the figures for the review and logs the energy cost of every GPU run.",
     [("plots.py: running_mean(), plot_running_dice(), plot_alpha(), plot_examples()",
       "Per-image rows and saved masks",
       "Running mean Dice (SAM, SAM in boxes, ours), α over time, example outlines",
       "running_dice.png, alpha.png, examples.png"),
      ("carbon.py: track()",
       "Project name and output folder",
       "Wraps a run with CodeCarbon (no-op if CodeCarbon is missing)",
       "One row per run in results/emissions.csv (duration, kWh, kg CO₂-eq)")]),
    ("Colab notebook and demo", BOTH := f"{UTKARSH}; {SRISHTI}", ["US1.6", "US2.8"],
     "One notebook runs every GPU step on Colab, and a Gradio demo shows the method to the panel.",
     [("notebooks/colab_run.ipynb",
       "GitHub repository; Google Drive folder with datasets",
       "Checks the GPU, clones the repo, installs requirements, mounts Drive, then runs prepare → cache → "
       "baseline → reproduction → stream → plots; every step resumes; a LIMIT option for a dry run",
       "results/ on Drive and results.zip to copy into the repository"),
      ("app/demo.py: segment(), report(), replay_figure(), build_ui()",
       "An image and a box typed as x1, y1, x2, y2 (or a dataset image); a saved learner checkpoint; "
       "results/",
       "Runs SAM 2 and the frozen learner on the box; draws the outlines; replays a saved stream",
       "Outlines of SAM, SAM in boxes and ClinSAM-Loop with their Dice (when a mask is known); "
       "learning-curve plot")]),
]

PLANNED = [
    ("Confidence-aware case selection (Epic 3, Sprint 2)", ["US3.1", "US3.2", "US3.3", "US3.4"]),
    ("Imperfect feedback and clinician effort (Epic 4, Sprint 2)", ["US4.1", "US4.2", "US4.3", "US4.4"]),
    ("Validation and dashboard (Epic 5, Sprint 3)", ["US5.1", "US5.2", "US5.3", "US5.4"]),
]


def story_block(doc, sid):
    s = STORY[sid]
    para(doc, f"**{sid}** ({s['moscow']}, {s['sprint']}): {s['story']}", size=11, after=2
         ).paragraph_format.keep_with_next = True
    para(doc, "Acceptance criteria:", size=10, italic=True, after=1).paragraph_format.keep_with_next = True
    bullets(doc, s["ac"], size=10)
    para(doc, f"Traces to: {s['traces']} · Status: {s['status']}", size=9, italic=True, after=6)


def build() -> Path:
    doc = Document(str(TEMPLATE))
    clear_body_after(doc, keep=1)          # keep "Functional Document"; drop labels and the two examples
    title_block(doc, [
        (TITLE, 13, True),
        ("Sprint 1 Functional Document · Review 1", 12, False),
        (f"{UTKARSH} (RA2311047010079) · {SRISHTI} (RA2311047010102)", 12, False),
        ("Guide: Dr. M. S. Abirami, Associate Professor, Department of Computational Intelligence", 12, False),
        ("SRM Institute of Science and Technology, Kattankulathur · Version 1.0, 30 December 2026", 11, False),
    ])
    page_numbers(doc, "ClinSAM-Loop · Functional Document · v1.0")

    heading(doc, "1. Introduction")
    para(doc, "Segmentation means outlining exactly where a lesion is in a medical image. It is an early step "
              "in detecting colorectal and skin cancer. Foundation models such as the Segment Anything Model "
              "(SAM) and SAM 2 can do this from a simple box prompt. However, they make mistakes on medical "
              "images, where lesions are blurry and have unclear edges. When a clinician corrects those "
              "mistakes, the model does not learn, so it repeats them on the next patient. ClinSAM-Loop keeps "
              "SAM 2 frozen and adds a small auxiliary U-Net that learns from every correction during use, "
              "following AuxOL [1]. Later sprints add a confidence score that sends only uncertain cases to the "
              "clinician, uncertainty heatmaps, click-based corrections and a clinician dashboard.",
         align="justify")
    para(doc, f"This document describes what the system does in Sprint 1 (29 December 2026 – 9 January 2027): "
              f"Epic 1 (baseline and data pipeline, owner {SRISHTI}) and Epic 2 (SAM 2 online learner, owner "
              f"{UTKARSH}). Each feature lists its user stories with acceptance criteria and MoSCoW priority. "
              f"Each module is given as input → processing → output, matching the code in src/clinsam/. "
              f"Experimental results are not reported here. Where a result is needed it reads {PENDING}.",
         align="justify")

    heading(doc, "2. Product Goal")
    para(doc, "The goal of Sprint 1 is a working, tested and reproducible research pipeline that:", after=2)
    numbered(doc, [
        "prepares the polyp and skin-lesion datasets and scores frozen SAM 2 on them (the baseline);",
        "reproduces AuxOL Table I with frozen SAM-H on the PraNet polyp test split, to validate our "
        "implementation against the published result (Kvasir target: within about 1 Dice point of 93.00 "
        "[1]); and",
        "runs the SAM 2 online learner on a prequential stream and shows whether it improves over SAM 2 "
        "alone, measured against SAM 2 cut to its boxes.",
    ])
    para(doc, "The longer-term product goal (Sprints 2–3) is a clinician-in-the-loop tool that asks for review "
              "only when it is unsure and becomes more accurate with every correction.", align="justify")

    heading(doc, "3. Demography (Users, Location)")
    heading(doc, "Users", 2)
    table(doc, ["User", "Who", "Characteristics", "Sprint"], [
        ["Researcher", f"{UTKARSH}, {SRISHTI}", "Run experiments, change configs, read all results", "1–3"],
        ["Guide / review panel", "Dr. M. S. Abirami; Review 1 panel", "Read documents and results; watch the demo",
         "1–3"],
        ["Simulated clinician", "Ground-truth masks of the public datasets",
         "Gives a perfect correction after each image (as in AuxOL Sec. IV-A [1])", "1"],
        ["Clinician (endoscopist, dermatologist)", "Target end user, not yet involved",
         "Limited time; gives quick, imperfect click corrections", "3 (dashboard)"],
    ], widths=[3.6, 4.4, 6.0, 2.5], size=9)
    heading(doc, "Location", 2)
    bullets(doc, [
        "Development: SRM IST, Kattankulathur, Chennai, India (student laptops, CPU).",
        "Computation: Google Colab (Tesla T4 GPU) with Google Drive storage.",
        "Data origin: public datasets from Norway (Kvasir-SEG, Vestre Viken), Spain (CVC-ClinicDB, Barcelona), "
        "Portugal (PH2, Hospital Pedro Hispano) and the international ISIC archive.",
        "Target clinical setting: endoscopy and dermatology clinics. No hospital deployment in this project.",
    ], size=11)

    heading(doc, "4. Business Processes")
    para(doc, "The key processes, in the order they run:", after=2)
    for name, text in [
        ("Data intake", "Download each public dataset to Google Drive (some need a manual download), convert "
                        "it to the common layout and check the counts."),
        ("Baseline scoring", "Run frozen SAM 2 (and SAM-H) once per image, cache the logits and score SAM alone."),
        ("Reproduction", "Run the official AuxOL code and our implementation on the PraNet split and compare "
                         "with Table I."),
        ("Online learning stream", "For each image in a random order: predict, score against the ground truth, "
                                   "then learn from the correction. Repeat for seeds 0, 1 and 2."),
        ("External validation", "Freeze the U-Net and score an unseen dataset."),
        ("Reporting", "Copy results/ from Drive into the repository, commit, and generate the figures, tables "
                      "and review documents from those files only."),
        ("Project tracking", "Daily stand-up notes in OneNote; tasks, owners and dates in MS Planner; code and "
                             "results on GitHub."),
    ]:
        para(doc, f"**{name}:** {text}", size=11, after=3)

    heading(doc, "5. Features")
    para(doc, "Sprint 1 delivers Features #1–#8. Each feature gives its owner, a description, its user stories "
              "with acceptance criteria and MoSCoW priority, and the input → processing → output of every module "
              "involved. Features #9–#11 are planned for Sprints 2–3 and are listed with their user stories only.",
         align="justify")
    for n, (name, owner, sids, desc, modules) in enumerate(FEATURES, 1):
        heading(doc, f"Feature #{n}: {name}", 2)
        para(doc, f"**Owner:** {owner}", size=11, after=2)
        para(doc, f"**Description:** {desc}", size=11, align="justify")
        para(doc, "**User Story**", size=11, after=2).paragraph_format.keep_with_next = True
        for sid in sids:
            story_block(doc, sid)
        table(doc, ["Module / function", "Input", "Processing", "Output"],
              [list(m) for m in modules], widths=[3.6, 3.7, 5.4, 3.8], size=8.5,
              caption=f"Feature #{n}: input → processing → output")
    for n, (name, sids) in enumerate(PLANNED, len(FEATURES) + 1):
        heading(doc, f"Feature #{n}: {name}", 2)
        para(doc, "**Status:** planned; not implemented in Sprint 1.", size=11, after=2)
        para(doc, "**User Story**", size=11, after=2).paragraph_format.keep_with_next = True
        for sid in sids:
            story_block(doc, sid)
    heading(doc, "Out of scope (Won't, this project)", 3)
    for sid in ("US5.5", "US5.6"):
        para(doc, f"**{sid}:** {STORY[sid]['story']}", size=10, after=3)

    heading(doc, "Results status", 3)
    table(doc, ["Measure", "Value"], [
        ["SAM 2 baseline Dice (Kvasir-SEG, ISIC 2018, CVC-ClinicDB-62)", PENDING],
        ["AuxOL reproduction, Kvasir Dice (target 93.00 from [1])", PENDING],
        ["ClinSAM-Loop final Dice and gain over SAM 2 in boxes (3 seeds)", PENDING],
        ["External-test Dice with the frozen U-Net", PENDING],
        ["Energy and CO₂ of the full runs", PENDING],
    ], widths=[9.5, 7.0], size=9)

    heading(doc, "6. Authorization Matrix")
    para(doc, "Define the roles and their corresponding access levels:", after=2)
    table(doc, ["Role", "Access Level"], [
        ["Researcher (team members)", "Full access: code, configs, Colab runs, Google Drive data and cache, "
                                      "results/, MS Planner and OneNote"],
        ["Guide", "Read access to the repository, documents and results; comment on the Planner board and "
                  "OneNote stand-ups; approves deliverables"],
        ["Review panel", "Read access to the submitted documents; views the live demo"],
        ["Public (GitHub visitor)", "Read access to code, configs and results/; no access to datasets on Drive, "
                                    "personal forms or the base-paper PDF (kept out of the repository)"],
        ["Clinician (Sprint 3 dashboard)", "Planned: upload an image, correct the outline and see the model "
                                           "update; no access to other users' images or to the code"],
    ], widths=[4.5, 12.0], size=10)
    para(doc, "Dataset licences are respected: datasets are downloaded from their official sources (or the "
              "labelled PH2 mirror) and are not redistributed in the repository.", size=11, align="justify")

    heading(doc, "7. Assumptions")
    bullets(doc, [
        "Google Colab provides a T4 GPU for long enough sessions; disconnects are handled by resumable steps.",
        "The datasets stay available from their sources; the PH2 Kaggle mirror is optional and labelled as "
        "unofficial.",
        "The ground-truth mask is an acceptable stand-in for a clinician's correction in Sprint 1, as in AuxOL "
        "Sec. IV-A [1]. Imperfect, click-based corrections are studied in Sprint 2.",
        "Frozen SAM 2 with box prompts is a fair baseline. Box prompts are derived from the ground truth, "
        "as in AuxOL.",
        "The official AuxOL code reflects how Table I was produced, so its settings are the default; the "
        "paper-text settings are an ablation.",
        "Team members are available for daily stand-ups, and the guide is available for feedback before "
        "Review 1 (9 January 2027).",
        "No patient-identifiable data is used; all images are from public, de-identified datasets.",
    ], size=11)

    heading(doc, "References")
    para(doc, "[1] T. Huang, T. Zhou, W. Xie, S. Wang, Q. Dou, and Y. Zhang, \"On-the-fly improving segment "
              "anything for medical image segmentation using auxiliary online learning,\" IEEE Trans. Med. Imag., "
              "vol. 44, no. 10, Oct. 2025, doi: 10.1109/TMI.2025.3548985.", size=10)
    para(doc, "Full reference list: 05_Architecture_Document.docx.", size=10, italic=True)

    doc.save(str(OUT))
    return OUT


if __name__ == "__main__":
    assert all(sid in STORY for f in FEATURES for sid in f[2]), "unknown story id"
    assert {s["id"] for s in STORIES if s["sprint"] == "Sprint 1"} <= {sid for f in FEATURES for sid in f[2]}, \
        "every Sprint 1 story must belong to a feature"
    print("wrote", build().relative_to(ROOT))
