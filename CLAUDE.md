# ClinSAM-Loop — instructions for Claude Code

You are helping two final-year B.Tech AI students at SRM IST Kattankulathur (Dept. of Computational Intelligence, CINTEL) build their research-oriented major project and prepare for **Review 1 on 9 January 2027**.

- Students: **Utkarsh Mallik (RA2311047010079)** and **Srishti Mishra (RA2311047010102)**
- Guide: **Dr. M. S. Abirami**, Associate Professor, CINTEL
- Project type: **Research-oriented**, assessed on Research Readiness Level (RRL). Review 1 target: **RRL 3–4**.

Read these before starting any work, in this order:
1. `docs/project_brief.md` — the research problem, gaps, objectives, method and datasets (what was presented at Review 0).
2. `docs/review1_requirements.md` — every Review 1 deliverable, the marking rubric and the RRL rules.
3. `reference/AuxOL_base_paper_TMI2025.pdf` — the base paper. Our method builds on it.
4. `templates/` — the college templates. Every document we submit must follow its template's headings and order.

## How to work with the student

- **Teach as you build.** The student must explain every part to a panel and is marked individually. After each module, write a short plain-language explanation in `docs/learn/<module>.md`: what it does, why we chose it, how it works step by step, and 3–5 questions a panel might ask with short answers. Keep sentences short and avoid jargon, or explain it when you use it.
- **Small steps.** Finish one module, test it, commit it, explain it, then move on.
- **Ask before big decisions** that are hard to undo (changing datasets, metrics or objectives).
- Casual, direct tone in chat. Polished, formal tone in submitted documents.

## Hard rules

1. **Never fabricate results, numbers, citations or stand-up records.** Every number in a document, table, slide or article must come from a file in `results/` produced by our code. If results don't exist yet, write `[PENDING – run notebooks/colab_run.ipynb]` instead of a number.
2. **Only cite real papers.** Use the reference list in `docs/project_brief.md`. If you add a new citation, verify it exists (title, authors, venue, year) and tell the student.
3. **Don't overclaim.** Sprint 1 implements Epic 1 and Epic 2 only. Confidence-aware selection, heatmaps, click corrections and the clinician dashboard are later sprints. Say so plainly.
4. **The GPU work runs on Google Colab**, not on the student's laptop. Code must run on CPU for tests (tiny synthetic data, mocked SAM 2) and on a Colab T4 GPU for real experiments.
5. Commit after each working step with a clear message, and push to GitHub when a remote is set.

## Technical plan (Sprint 1 scope)

### Repository layout
```
clinsam-loop/
  src/clinsam/
    data.py          # dataset loaders, mask binarising, box prompts, crops
    sam2_wrapper.py  # SAM 2 image predictor with box prompts, returns logits
    cache.py         # run SAM 2 once per image, save logits to disk
    unet.py          # auxiliary U-Net
    auxol.py         # online learner: fusion, adaptive alpha, online batch
    metrics.py       # Dice, IoU, HD95
    carbon.py        # CodeCarbon wrapper
  scripts/           # download/prepare data, cache SAM 2, run baseline, run online stream, make plots
  configs/           # YAML configs per dataset/experiment
  notebooks/colab_run.ipynb  # one notebook that runs everything on Colab
  app/demo.py        # Gradio demo for the review
  tests/             # pytest, CPU only, synthetic data, mocked SAM 2
  results/           # CSV/JSON/PNG outputs (committed)
  docs/              # brief, requirements, learn/, review1/ deliverables
```

### Data (Epic 1)
- Datasets: **Kvasir-SEG** (1,000 polyp images), **CVC-ClinicDB** (612), **ISIC 2018 Task 1** (2,594 train / 100 val / 1,000 test), **PH2** (200).
- Sprint 1 streams: Kvasir-SEG (external test: the 62 CVC-ClinicDB images in the PraNet TestDataset) and ISIC 2018 Task 1 **validation + test** (1,100 images; the 10.4 GB training set is not used in Sprint 1). PH2: its official page (ADDI, fc.up.pt) is offline. An unofficial Kaggle mirror (spacesurfer/ph2-dataset) is an **optional** external test for ISIC in Sprint 1 (`configs/datasets/ph2.yaml`); label any PH2 result as from the mirror. If time is short, finish Kvasir-SEG fully first.
- Write `scripts/prepare_data.py` that takes datasets already downloaded into a Google Drive folder and converts them to one layout: `images/*.png|jpg`, `masks/*.png` with values 0/1. Threshold masks at 128 (Kvasir masks are JPEG-compressed). Verify official download sources yourself; don't guess URLs. Where a dataset needs a manual download (form or request), say so in the README.
- Box prompt = tight bounding box of each connected component of the mask (one box per object; some Kvasir images have several polyps). Also support optional box jitter (AuxOL Sec. IV-F) for later.

### AuxOL reproduction (Epic 1, decided 29 Dec 2026)
- Reproduce AuxOL Table I with frozen SAM-H (`sam_vit_h_4b8939.pth`) on the PraNet polyp test split, using the official code (https://github.com/qianxihaoyue/AuxOL) and its settings. Cross-check with our own implementation (`auxol_code` config). Kvasir is the main comparison row. Full details and the paper-vs-code differences: `docs/reproduction_plan.md`.
- SAM 2 stays the main backbone for everything else.
- **Fallback:** if it hasn't run by 9 Jan 2027, report Epic 1 as "SAM 2 baseline", move the reproduction to Sprint 2, and say so honestly. Never claim a reproduction we didn't run.

### SAM 2 (Epic 1 baseline)
- Use the official `facebookresearch/sam2` package and `SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-small")` (tiny is fine if Colab memory is tight). Box prompt, `multimask_output=False`, keep **logits**.
- SAM 2 is **frozen**. Run it once per image and cache logits (`cache.py`), so online-learning experiments are fast and repeatable.
- Baseline result = SAM 2 alone on every dataset: mean ± std of Dice, IoU, plain HD (as AuxOL reports it) and HD95.

### Online learner (Epic 2) — follows the official AuxOL code (decided 29 Dec 2026)
Default settings = the official AuxOL code's (`learner: auxol_code`), because that code produced Table I. The paper-text variant stays available as config options for a later ablation (`learner: auxol_paper`). Differences: `docs/reproduction_plan.md`.
- Auxiliary model: U-Net (milesial-style, bilinear, 17.3M), input = image crop inside the box resized to **128×128**, plus SAM 2's mask **binarised at 0.5** as a 4th channel (AuxOL Sec. III-C.2). Paper option: 256×256 and the probability map. Random init by default; ImageNet encoder is a config option.
- Fusion: `y = sigmoid(alpha * s + (1 - alpha) * u)` on logits.
- Adaptive alpha: after each correction, grid-search alpha in [0, 1] (step 0.05) for the best Dice against the correction; use the mean of the last K=5 optimal alphas for the next image. Start at alpha≈1.
- Correction = ground-truth mask (simulated clinician), as in AuxOL Sec. IV-A. Imperfect/click corrections are Sprint 3.
- Online batch: size k=32; when full, **drop the oldest** sample (FIFO, as in the code). Paper option: replace the lowest-loss sample if the new loss is higher. Loss: **weighted BCE + weighted IoU** (`structure_loss`, as in the code); paper option: Dice + BCE. Optimiser: AdamW, lr 5e-4, weight decay 5e-4. One step per box.
- Boxes: drop ground-truth components smaller than 16 px in width or height (as in the code).
- Metrics: Dice and IoU (threshold 0.5, smoothing 1, per image), plain HD clipped to the image diagonal (comparable with AuxOL), and HD95 alongside it.
- **Evaluation protocol (prequential):** score each image **before** the model learns from it. Report the running mean Dice over the stream and the final mean, compared with SAM 2 alone. Run 3 random stream orders (seeds 0, 1, 2) and report mean ± std. After the stream, freeze the U-Net and evaluate on the external dataset.
- Plots: running Dice vs image index (SAM 2 alone vs ClinSAM-Loop), alpha over time, example images (image, ground truth, SAM 2, ours).

### Demo
- `app/demo.py` (Gradio): pick or upload an image plus box → show the SAM 2 outline, our fused outline and their Dice; a tab that replays the online stream and plots the learning curve from `results/`.

### Sustainability
- Wrap experiment runs with **CodeCarbon** and log to `results/emissions.csv`. Review 1 needs one logged test run. (If the team chose a different tool at Review 0, switch to it.)

### Colab notebook
`notebooks/colab_run.ipynb` must: check the GPU, clone the GitHub repo, install requirements, mount Google Drive (datasets and cache live there), run prepare → cache → baseline → online stream → plots, and zip `results/` for download. The student then copies `results/` into the local repo and commits it.

## Deliverables for Review 1
See `docs/review1_requirements.md`. Put them in `docs/review1/`. Use the college templates in `templates/` (python-docx, openpyxl and python-pptx are fine). Diagrams need legends. Fill numbers only from `results/`.
