"""Build docs/review1/05_Architecture_Document.docx from templates/Architecture_Document_template.docx.

    python docs/review1/tools/make_diagrams.py      # figures first
    python docs/review1/tools/make_arch_doc.py

Keeps the template's title paragraph, removes its instruction paragraph and writes the document in
Times New Roman. No experimental number is written here: results are [PENDING] until results/ has them.
"""

from __future__ import annotations

import sys
from pathlib import Path

from docx import Document

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backlog import SRISHTI, UTKARSH  # noqa: E402
from docx_common import (PENDING, ROOT, bullets, clear_body_after, figure, heading, numbered,  # noqa: E402
                         page_numbers, para, table, title_block)

TEMPLATE = ROOT / "templates" / "Architecture_Document_template.docx"
OUT = ROOT / "docs" / "review1" / "05_Architecture_Document.docx"
TITLE = "ClinSAM-Loop: Confidence-Aware Learning from Clinician Feedback for Medical Image Segmentation"


def build() -> Path:
    doc = Document(str(TEMPLATE))
    clear_body_after(doc, keep=1)          # keep "Architecture Document", drop the instruction text
    title_block(doc, [
        (TITLE, 13, True),
        ("Research-oriented major project · Review 1 (Sprint 1)", 12, False),
        (f"{UTKARSH} (RA2311047010079) · {SRISHTI} (RA2311047010102)", 12, False),
        ("Guide: Dr. M. S. Abirami, Associate Professor, Department of Computational Intelligence", 12, False),
        ("SRM Institute of Science and Technology, Kattankulathur · Version 1.0, 30 December 2026", 11, False),
    ])
    page_numbers(doc, "ClinSAM-Loop · Architecture Document · v1.0")

    # ------------------------------------------------------------------ 1
    heading(doc, "1. Introduction and scope")
    para(doc, "ClinSAM-Loop segments lesions (colon polyps and skin lesions) with a frozen foundation model, "
              "SAM 2, and improves on it during use by learning from each correction with a small auxiliary "
              "U-Net. The method builds on AuxOL [1]. This document describes the software architecture: the "
              "chosen architectural style and the alternatives considered, the high-level design (HLD), the "
              "low-level design (LLD), and the use case, class, data flow, component, sequence and deployment "
              "diagrams. It also compares the alternative methods, datasets and baselines considered.",
         align="justify")
    para(doc, "**Scope of this version.** Sprint 1 (29 December 2026 – 9 January 2027) implements Epic 1 "
              "(data pipeline, SAM baselines and the AuxOL reproduction) and Epic 2 (the online learner). "
              "Confidence-aware case selection, uncertainty heatmaps, click-based corrections and the clinician "
              "dashboard are Epics 3–5 in Sprints 2 and 3. They appear in this document only as planned "
              "extensions and are drawn with dashed outlines. They are not implemented yet.", align="justify")
    para(doc, f"**Results.** No experimental result is reported in this document. Every value that depends on a "
              f"run is shown as {PENDING} until the Colab notebook has produced it in results/.",
         align="justify")

    # ------------------------------------------------------------------ 2
    heading(doc, "2. Architectural style")
    heading(doc, "2.1 Chosen style: modular monolith with a batch pipeline", 2)
    para(doc, "ClinSAM-Loop is built as a **monolithic architecture**: one Python package (src/clinsam/) "
              "deployed and run as a single unit. Inside the package, the code is split into modules with one "
              "job each (data, SAM wrapper, cache, U-Net, online learner, stream runner, metrics, plots, "
              "carbon). The modules are connected as a batch pipeline: prepare → cache SAM logits → baseline → "
              "online stream → plots. Command-line scripts, the Colab notebook and the Gradio demo are thin entry "
              "points that call the same package, so all three always run the same code.", align="justify")
    para(doc, "The reasons for this choice are:")
    bullets(doc, [
        "**Strict order matters.** The prequential protocol scores each image before the model learns from it, "
        "and the U-Net weights after image t are the input state for image t+1. One process holding that "
        "state in memory is the simplest correct design. A distributed design would add ordering and "
        "consistency problems without any gain.",
        "**One GPU.** The heavy work (SAM 2, SAM-H, U-Net training) runs on a single Google Colab T4 GPU. "
        "Splitting the work into services would not add GPUs. It would only add network copies of images and "
        "logits.",
        "**Reproducibility.** One package with fixed seeds, cached SAM logits and versioned YAML configs gives "
        "the same result on every run. This is a core requirement for research.",
        "**Team size and time.** Two students have 12 days in Sprint 1. A monolith has the least "
        "infrastructure to build, test and explain.",
        "**Testability.** Every module has CPU unit tests (pytest) with synthetic data and a mocked SAM, so the "
        "whole pipeline can be tested on a laptop without a GPU.",
    ])

    heading(doc, "2.2 Comparison with the alternative styles", 2)
    table(doc, ["Criterion", "Monolithic (chosen)", "Microservices", "Event-driven", "Serverless"], [
        ["Fit to a strictly ordered online-learning loop", "High: one process holds U-Net and α state",
         "Low: state shared across services", "Medium: needs ordered queues", "Low: stateless functions"],
        ["GPU access (single Colab T4)", "Direct", "One GPU shared by services", "Direct for one consumer",
         "GPU functions limited and costly"],
        ["Reproducibility of experiments", "High (seeds, cache, configs)", "Medium", "Medium (timing-dependent)",
         "Medium (cold starts, versions)"],
        ["Build and test effort for 2 students", "Low", "High (APIs, containers)", "Medium–high (broker)",
         "Medium (cloud setup)"],
        ["Data movement (images, logits)", "In memory / local disk", "Over the network", "Through the broker",
         "Through object storage"],
        ["Running cost", "Free tier (Colab, Drive)", "Hosting per service", "Broker hosting",
         "Pay per call; GPU tiers paid"],
        ["Scaling to many clinicians", "Limited (one process)", "High", "High", "High"],
        ["Fit for Sprint 3 dashboard", "Good for a single-user demo", "Good for multi-user",
         "Good for correction events", "Good for light inference"],
    ], widths=[4.2, 3.4, 3.0, 3.0, 3.0], size=9,
        caption="Table 1. Architectural styles compared against the project's criteria")
    para(doc, "Microservices and serverless designs scale better to many users, but this project has one "
              "research user and one GPU. In this setting their costs (network transfer, deployment effort, loss "
              "of strict ordering) outweigh the benefits. An event-driven design, where each clinician correction "
              "is an event that triggers a U-Net update, is the natural next step if the Sprint 3 dashboard has "
              "to serve several clinicians at once. The package boundaries in Section 3 keep that change cheap: "
              "the learner would sit behind a queue without code changes inside it. This is a possible "
              "extension, not part of Sprint 1.", align="justify")

    # ------------------------------------------------------------------ 3
    heading(doc, "3. High-level design (HLD)")
    figure(doc, "fig1_hld.png", "Figure 1. High-level design. Legend inside the figure: fill colour = type of "
           "element; solid arrow = data flow; dashed = planned (Sprints 2–3).")
    para(doc, "The system has three layers (Figure 1).", align="justify")
    bullets(doc, [
        "**Data layer.** The public datasets are converted to one layout (images/ and 0/1 masks/). A box prompt "
        "is the tight box around each connected lesion region. Frozen SAM 2.1-small (SAM-H for the AuxOL "
        "reproduction) is run once per image with these boxes, and its logits are cached to disk.",
        "**Model layer.** The online learner reads the cached SAM logits, runs the auxiliary U-Net on the "
        "box crop, fuses the two with an adaptive weight α, and learns from the correction after the image "
        "has been scored. In Sprint 1 the correction is the ground-truth mask, which plays the clinician "
        "(as in AuxOL Sec. IV-A [1]).",
        "**Evaluation and output layer.** The stream runner scores every image before the model learns from it "
        "(prequential protocol), repeats the stream for 3 random orders, then freezes the U-Net and tests on an "
        "external dataset. Metrics, plots and CodeCarbon energy logs go to results/. The Gradio demo reads "
        "the same results/ and model checkpoint.",
    ])
    table(doc, ["Component", "Module(s)", "Responsibility"], [
        ["Data pipeline", "prepare.py, data.py", "Convert datasets, binarise masks at 128, make box prompts, crops"],
        ["SAM wrapper", "sam2_wrapper.py", "Run frozen SAM 2 or SAM-H with box prompts; return logits"],
        ["Logits cache", "cache.py", "Run SAM once per image; store boxes, logit crops and merged mask (.npz)"],
        ["Auxiliary model", "unet.py", "U-Net (17.3M parameters as in [1]); optional ResNet-34 encoder"],
        ["Online learner", "auxol.py", "Inputs, fusion, adaptive α, online batch, loss, AdamW step"],
        ["Stream runner", "stream.py, baseline.py", "Prequential loop, seeds, external test, summaries"],
        ["Metrics", "metrics.py", "Dice, IoU, HD (clipped to diagonal), HD95"],
        ["Reporting", "plots.py, carbon.py", "Running-Dice, α and example plots; CodeCarbon log"],
        ["Entry points", "scripts/, notebooks/, app/demo.py", "CLI, Colab notebook, Gradio demo"],
    ], widths=[3.3, 4.0, 9.2], size=9, caption="Table 2. HLD components")

    # ------------------------------------------------------------------ 4
    heading(doc, "4. Low-level design (LLD)")
    figure(doc, "fig2_lld.png", "Figure 2. LLD of the online learner for one box. Legend inside the figure; "
           "dashed arrows = state carried to later boxes.")
    para(doc, "For every box in an image, OnlineLearner.process() runs these steps (Figure 2):")
    numbered(doc, [
        "Crop the image to the box. Build a 4-channel input: RGB plus SAM's mask binarised at 0.5 "
        "(stored as 0/255), resized to 128×128 (make_input()).",
        "Add the crop and its correction (the ground-truth crop, resized and thresholded, make_target()) to the "
        "online batch. When the batch already holds 32 samples, drop the oldest (FIFO).",
        "Run the U-Net on the whole batch. Keep the output u for the current crop, taken before the "
        "weight update, and resize it back to the crop size.",
        "Compute the loss on the batch and take one AdamW step (lr 5×10⁻⁴, weight decay 5×10⁻⁴).",
        "Find the best α for this box: the value in {0, 0.05, …, 1} whose fused map σ(α·s + (1−α)·u) has the "
        "highest soft Dice against the correction. Store it.",
        "Fuse with α equal to the mean of the best α of the 5 previous boxes (α = 1, i.e. SAM alone, for "
        "the first 5 boxes). Threshold at 0.5 and paste the crop back into a full-size mask. Overlapping "
        "boxes are combined by union.",
    ])
    para(doc, "The prediction for a box never uses that box's own correction: α comes from earlier boxes. "
              "The u used here is the output before the weight update, as in the official AuxOL code. "
              "The image-level score is computed by the stream runner on this prediction, so each image is "
              "graded before its correction can affect any prediction.", align="justify")
    table(doc, ["Setting (LearnerConfig)", "auxol_code (default)", "auxol_paper (ablation, Sprint 2)"], [
        ["fourth_channel", "binary (SAM prob > 0.5)", "prob (SAM probability map)"],
        ["crop_size / crop_resize", "128 / PIL RGBA resize (as the code)", "256 / OpenCV resize"],
        ["loss", "structure_code: BCE (batch mean) + weighted IoU", "dice_bce: Dice + BCE"],
        ["replacement", "fifo (drop oldest)", "lowest_loss (replace easiest sample)"],
        ["batch_size, lr, weight_decay", "32, 5e-4, 5e-4", "32, 5e-4, 5e-4"],
        ["alpha_step, alpha_k, alpha_init", "0.05, 5, 1.0", "0.05, 5, 1.0"],
        ["unet / pretrained", "unet (17.3M), random init", "unet, random init (resnet34_unet as option)"],
    ], widths=[4.5, 6.0, 6.0], size=9,
        caption="Table 3. Learner settings: official-code preset (default) and paper-text preset")
    para(doc, "**Data formats.**", after=2)
    bullets(doc, [
        "Prepared dataset: <root>/images/<name>.png and <root>/masks/<name>.png (0/1), plus manifest.csv "
        "and summary.json with counts and warnings.",
        "Cache: one <name>.npz per image with boxes (int32), image size, SAM scores, the merged SAM mask "
        "(bit-packed) and one float16 logit crop per box; meta.json records backbone, box rule and versions. "
        "Files are written atomically, so a Colab disconnect never leaves a half-written file.",
        "Results: results/baseline/… per-image CSV and summary JSON; results/stream/<experiment>/<stream>/… "
        "per-image CSVs, seed summaries, running_dice.png, alpha.png, examples.png; results/emissions.csv.",
    ], size=11)

    # ------------------------------------------------------------------ 5
    heading(doc, "5. Design diagrams")
    para(doc, "Each diagram carries its own legend. The diagrams are generated from code "
              "(docs/review1/tools/make_diagrams.py), and the names in them are the real module, class and "
              "function names in src/clinsam/.", align="justify")
    heading(doc, "5.1 Use case diagram", 2)
    figure(doc, "fig3_usecase.png", "Figure 3. Use case diagram. Green = Sprint 1; dashed = later sprints.",
           width_cm=14.5)
    para(doc, "The researcher prepares data, caches SAM logits (with energy logging included), scores the SAM "
              "baseline, runs the online stream (which includes the external test and the correction), and "
              "reproduces AuxOL. In Sprint 1 the correction comes from a simulated clinician, the ground-truth "
              "mask. The panel views the demo. Flagging uncertain cases, click corrections and the dashboard "
              "are planned for the clinician actor in later sprints.", align="justify")
    heading(doc, "5.2 Class diagram", 2)
    figure(doc, "fig4_class.png", "Figure 4. Class diagram of the main classes, with their attributes and "
           "methods.")
    para(doc, "SegDataset holds a list of Samples. SamBoxSegmenter wraps either SAM2ImagePredictor or the SAM-H "
              "SamPredictor behind one predict_boxes() method that returns BoxPrediction objects. "
              "OnlineLearner owns one UNet and one AdamW optimiser, and uses a LearnerConfig chosen from "
              "PRESETS. The cache, metrics and stream modules are plain functions.", align="justify")
    heading(doc, "5.3 Data flow diagram (DFD)", 2)
    figure(doc, "fig5_dfd.png", "Figure 5. DFD Level 0 (context) and Level 1. Circles = processes, "
           "boxes = external entities, open rectangles = data stores.")
    para(doc, "At Level 0 the system takes images and masks from the dataset hosts and corrections from the "
              "correction source, and returns metrics, plots and outlines. At Level 1, process 1.0 prepares "
              "data (store D1), 2.0 runs frozen SAM into the logits cache (D2), 3.0 learns and fuses (writing "
              "U-Net checkpoints to D4), 4.0 scores against the ground truth into results (D3), and 5.0 reports "
              "and runs the demo.", align="justify")
    heading(doc, "5.4 Component diagram", 2)
    figure(doc, "fig6_component.png", "Figure 6. Component diagram: entry points, the clinsam package and "
           "external dependencies.")
    heading(doc, "5.5 Sequence diagram", 2)
    figure(doc, "fig7_sequence.png", "Figure 7. Sequence diagram for one image of the prequential stream.",
           width_cm=15.5)
    para(doc, "The diagram shows the order that makes the evaluation fair. The learner returns its prediction "
              "for the image, the prediction is scored, and only weights updated from earlier boxes and images "
              "were used to make it.", align="justify")
    heading(doc, "5.6 Deployment diagram", 2)
    figure(doc, "fig8_deployment.png", "Figure 8. Deployment diagram: laptop, GitHub, Google Colab (T4), "
           "Google Drive and external hosts.")
    para(doc, "Code is written and unit-tested on the laptop (CPU) and pushed to GitHub. The Colab notebook "
              "clones the repository, mounts Google Drive (datasets, cache, checkpoints and results persist "
              "there between sessions), downloads model weights from Hugging Face (SAM 2.1) and Meta's CDN "
              "(SAM-H), and runs every step on the T4 GPU. Results are zipped, copied into the repository's "
              "results/ and committed, so every reported number is traceable to a file.", align="justify")

    # ------------------------------------------------------------------ 6
    heading(doc, "6. Alternatives compared")
    heading(doc, "6.1 Methods", 2)
    table(doc, ["Approach", "Learns from corrections during use?", "Needs an offline training set?",
                "Changes the foundation model?", "Decision"], [
        ["Frozen SAM / SAM 2 with box prompts", "No", "No", "No", "Baseline"],
        ["Full fine-tuning of SAM on medical data", "No (offline)", "Yes", "Yes, all weights",
         "Rejected: heavy GPU cost; forgets"],
        ["Adapter / prompt tuning: SAM-Adapter [5], PP-SAM [2]", "No (offline)", "Yes", "Small added layers",
         "Rejected for Sprint 1: offline"],
        ["Medical SAM variants: MedSAM (backbone in [1]), I-MedSAM [4]", "No", "Yes (pre-trained)",
         "Yes", "Possible backbone later"],
        ["Training-free memory for SAM 2 [3]", "No (video memory)", "No", "No",
         "Rejected: built for video, no learning"],
        ["Continual test-time adaptation [14]", "Unsupervised only", "Source model", "Yes",
         "Rejected: no clinician signal; drift"],
        ["Interactive segmentation learning from corrections [9], [10]", "Yes", "Yes", "Yes",
         "Ideas used for Sprint 2–3 clicks"],
        ["Task-specific CNNs: PDLFBR-Net [7], MEFP-Net [8]", "No", "Yes", "n/a (no SAM)",
         "Rejected: one domain, offline"],
        ["**AuxOL: frozen SAM + online auxiliary U-Net [1]**", "**Yes**", "**No**", "**No**",
         "**Chosen base method**"],
    ], widths=[5.0, 2.8, 2.6, 2.6, 3.6], size=9, highlight_rows=(8,),
        caption="Table 4. Alternative methods compared")
    para(doc, "AuxOL fits the problem because the foundation model stays frozen (no forgetting, low cost), "
              "the small U-Net learns from each correction during use, and no labelled training set is needed "
              "before deployment. ClinSAM-Loop keeps this core and moves it to SAM 2. Later sprints add a "
              "confidence score that needs no ground truth, uncertainty heatmaps [12], [13] and noisy click "
              "corrections [15].", align="justify")

    heading(doc, "6.2 Backbone and auxiliary model", 2)
    table(doc, ["Option", "Role", "Why"], [
        ["SAM-H (ViT-H, 641.1M [1])", "AuxOL reproduction only", "AuxOL's own backbone; needed to compare with Table I"],
        ["**SAM 2.1-small (Hiera)**", "**Main backbone**", "Newer model; fits a Colab T4 with box prompts and logits"],
        ["SAM 2.1-tiny", "Fallback", "Use if Colab memory is tight"],
        ["MedSAM (93.7M [1])", "Not used in Sprint 1", "Medical pre-training; possible later comparison"],
        ["**U-Net, random init (17.3M [1])**", "**Auxiliary model**", "As in AuxOL; small enough to train online"],
        ["U-Net with ResNet-34 encoder (ImageNet)", "Config option", "Available for an ablation"],
    ], widths=[5.0, 3.8, 7.7], size=9, highlight_rows=(1, 4), caption="Table 5. Backbones and auxiliary models")

    heading(doc, "6.3 Datasets", 2)
    table(doc, ["Dataset", "Sprint 1 use", "Alternatives / notes"], [
        ["Kvasir-SEG [18], 1,000 polyp images", "Main stream", "Fully used; finished first if time is short"],
        ["PraNet polyp test split (ClinicDB 62, ColonDB 380, ETIS 196, Kvasir 100, CVC-300 60)",
         "AuxOL reproduction", "The split AuxOL Table I uses [1]"],
        ["CVC-ClinicDB [19]", "External test: the 62 PraNet test images",
         "All 612 images not used in Sprint 1, to keep the external test identical to AuxOL's"],
        ["ISIC 2018 Task 1 [16], val + test (1,100 images)", "Skin-lesion stream",
         "The 2,594-image training set (10.4 GB) is not needed for online learning"],
        ["PH2 [17], 200 images", "Optional external test",
         "Official page offline; unofficial Kaggle mirror, labelled as such"],
        ["GlaS, BUSI, RETOUCH (used in [1])", "Not used", "Outside our scope; dermoscopy is the untested domain"],
    ], widths=[6.0, 4.3, 6.2], size=9, caption="Table 6. Datasets: chosen and alternatives")

    heading(doc, "6.4 Baselines", 2)
    table(doc, ["Baseline", "Purpose", "Result"], [
        ["SAM 2.1-small, whole mask", "Plain frozen SAM 2 on each dataset", PENDING],
        ["**SAM 2.1-small cut to its boxes**", "**Reference for every gain we report**: equals our output at "
         "α = 1, so the gain isolates the U-Net's contribution", PENDING],
        ["SAM-H, box prompt", "Compare with AuxOL Table I (Kvasir: 90.34 in [1])", PENDING],
        ["SAM-H + AuxOL, official code (R1)", "Reproduction target (Kvasir: 93.00 in [1])", PENDING],
        ["SAM-H + our implementation, 5-part stream (R2) and Kvasir only (R3)", "Cross-check of our code", PENDING],
        ["SAM 2 + our learner, auxol_paper preset", "Ablation of paper-vs-code settings (Sprint 2)",
         "Planned, Sprint 2"],
    ], widths=[5.2, 7.0, 4.3], size=9, highlight_rows=(1,), caption="Table 7. Baselines")
    para(doc, "Table I values quoted from [1] are the paper's numbers, not ours. If the reproduction has not "
              "run by 9 January 2027, Epic 1 is reported as the SAM 2 baseline only, and the reproduction "
              "moves to Sprint 2.", italic=True, size=11, align="justify")

    heading(doc, "6.5 Metrics and evaluation protocol", 2)
    table(doc, ["Choice", "Chosen", "Alternative and reason"], [
        ["Overlap", "Dice and IoU (threshold 0.5, smoothing 1, per image)", "Pixel accuracy: misleading for small lesions"],
        ["Boundary", "Plain HD clipped to the image diagonal, and HD95", "HD only: comparable with [1] but outlier-sensitive"],
        ["Protocol", "Prequential: score each image before learning from it; 3 stream orders",
         "Train/test split: does not measure learning during use"],
        ["Generalisation", "Freeze the U-Net after the stream; test on an external dataset",
         "Same-dataset test only: hides overfitting"],
        ["Energy", "CodeCarbon per run → results/emissions.csv", "Manual estimate: not traceable"],
    ], widths=[2.8, 6.8, 6.9], size=9, caption="Table 8. Metrics and protocol")

    # ------------------------------------------------------------------ 7
    heading(doc, "7. Technology stack")
    table(doc, ["Layer", "Technology"], [
        ["Language", "Python 3"],
        ["Deep learning", "PyTorch; facebookresearch/sam2 (SAM 2.1); segment_anything (SAM-H)"],
        ["Image processing and metrics", "NumPy, SciPy, OpenCV, Pillow"],
        ["Configuration", "YAML files in configs/ (datasets and experiments)"],
        ["Testing", "pytest on CPU with synthetic data and a mocked SAM"],
        ["Compute and storage", "Google Colab (Tesla T4), Google Drive"],
        ["Demo", "Gradio (app/demo.py)"],
        ["Sustainability", "CodeCarbon"],
        ["Project management", "GitHub (code), MS Planner (tasks), OneNote (stand-ups)"],
    ], widths=[5.0, 11.5], size=10, caption="Table 9. Technology stack")

    # ------------------------------------------------------------------ 8
    heading(doc, "8. Non-functional requirements")
    bullets(doc, [
        "**Reproducibility:** fixed seeds (0, 1, 2), cached SAM logits, versioned configs, and results committed "
        "with the code.",
        "**Fault tolerance:** atomic cache writes, and per-seed resume after a Colab disconnect.",
        "**Privacy:** public, de-identified datasets only; no patient data is collected.",
        "**Sustainability:** energy and CO₂ of each run are logged with CodeCarbon (SDG 3 and SDG 9 framing).",
        "**Honesty of results:** no value is reported unless it is in results/.",
    ], size=11)

    # ------------------------------------------------------------------ 9
    heading(doc, "References")
    for ref in [
        "[1] T. Huang, T. Zhou, W. Xie, S. Wang, Q. Dou, and Y. Zhang, \"On-the-fly improving segment anything for "
        "medical image segmentation using auxiliary online learning,\" IEEE Trans. Med. Imag., vol. 44, no. 10, "
        "Oct. 2025, doi: 10.1109/TMI.2025.3548985.",
        "[2] M. M. Rahman, M. Munir, D. Jha, U. Bagci, and R. Marculescu, \"PP-SAM: Perturbed prompts for robust "
        "adaption of segment anything model for polyp segmentation,\" in Proc. CVPRW, 2024, pp. 4989–4995.",
        "[3] M. Yin, F. Wang, X. Ye, Y. Meng, and Z. Fu, \"Memory-augmented SAM2 for training-free surgical video "
        "segmentation,\" in Proc. MICCAI, LNCS 15969, 2025, pp. 328–337.",
        "[4] X. Wei, J. Cao, Y. Jin, M. Lu, G. Wang, and S. Zhang, \"I-MedSAM: Implicit medical image segmentation "
        "with segment anything,\" in Proc. ECCV, 2024, doi: 10.1007/978-3-031-72684-2_6.",
        "[5] T. Chen et al., \"SAM-Adapter: Adapting segment anything in underperformed scenes,\" in Proc. ICCVW, 2023.",
        "[7] Y. Peng, M. Feng, Z. Zhai, and Z. Zheng, \"PDLFBR-Net: Partial decoder localization and "
        "foreground-background refinement network for polyp segmentation,\" IEEE Access, vol. 12, "
        "pp. 114280–114294, 2024.",
        "[8] S. Hao et al., \"MEFP-Net: A dual-encoding multi-scale edge feature perception network for skin lesion "
        "segmentation,\" IEEE Access, vol. 12, pp. 140039–140052, 2024.",
        "[9] K. Sofiiuk, I. A. Petrov, and A. Konushin, \"Reviving iterative training with mask guidance for "
        "interactive segmentation,\" in Proc. IEEE ICIP, 2022.",
        "[10] T. Kontogianni, M. Gygli, J. Uijlings, and V. Ferrari, \"Continuous adaptation for interactive object "
        "segmentation by learning from corrections,\" in Proc. ECCV, 2020.",
        "[12] B. Lakshminarayanan, A. Pritzel, and C. Blundell, \"Simple and scalable predictive uncertainty "
        "estimation using deep ensembles,\" in Proc. NeurIPS, vol. 30, 2017.",
        "[13] G. Deng et al., \"SAM-U: Multi-box prompts triggered uncertainty estimation for reliable SAM in medical "
        "image,\" in Proc. MICCAI Workshops, LNCS 14394, 2023, pp. 368–377.",
        "[14] Q. Wang, O. Fink, L. Van Gool, and D. Dai, \"Continual test-time domain adaptation,\" in Proc. CVPR, "
        "2022, pp. 7201–7211.",
        "[15] H. Zhu, J. Shi, and J. Wu, \"Pick-and-learn: Automatic quality evaluation for noisy-labeled image "
        "segmentation,\" in Proc. MICCAI, LNCS 11769, 2019.",
        "[16] N. Codella et al., \"Skin lesion analysis toward melanoma detection 2018: A challenge hosted by the "
        "International Skin Imaging Collaboration (ISIC),\" arXiv:1902.03368, 2019.",
        "[17] T. Mendonça et al., \"PH2 – A dermoscopic image database for research and benchmarking,\" in Proc. "
        "IEEE EMBC, 2013, pp. 5437–5440.",
        "[18] D. Jha et al., \"Kvasir-SEG: A segmented polyp dataset,\" in Proc. MMM, 2020, pp. 451–462.",
        "[19] J. Bernal et al., \"WM-DOVA maps for accurate polyp highlighting in colonoscopy: Validation vs. "
        "saliency maps from physicians,\" Comput. Med. Imag. Graph., vol. 43, pp. 99–111, 2015.",
        "A. Kirillov et al., \"Segment anything,\" in Proc. ICCV, 2023.",
        "N. Ravi et al., \"SAM 2: Segment anything in images and videos,\" in Proc. ICLR, 2025.",
    ]:
        para(doc, ref, size=10, after=3)
    para(doc, "Reference numbers follow the project brief's list, so [6], [11] and [20] are not cited here.",
         size=9, italic=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))
    return OUT


if __name__ == "__main__":
    print("wrote", build().relative_to(ROOT))
