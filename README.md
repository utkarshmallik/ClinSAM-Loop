# ClinSAM-Loop

**Confidence-Aware Learning from Clinician Feedback for Medical Image Segmentation**
B.Tech AI major project, SRM IST Kattankulathur (CINTEL). Students: Utkarsh Mallik, Srishti Mishra. Guide: Dr. M. S. Abirami.

ClinSAM-Loop puts a frozen **SAM 2** next to a small **U-Net** that learns online from every clinician correction. It builds on AuxOL (Huang et al., IEEE TMI 2025). Sprint 1 covers Epic 1 (data pipeline, SAM 2 baseline, AuxOL reproduction with SAM-H) and Epic 2 (the SAM 2 online learner). Confidence-aware case selection, heatmaps, click corrections and the clinician dashboard come in later sprints.

## Status

| Part | State |
|---|---|
| Data pipeline (`src/clinsam/data.py`, `prepare.py`, `scripts/prepare_data.py`) | done, CPU-tested |
| SAM 2 / SAM-H wrapper, logits cache, metrics, baseline scripts | done, CPU-tested with a mocked SAM; real runs pending on Colab |
| AuxOL reproduction (SAM-H, PraNet split) | code ready (R1 official code, R2/R3 ours); runs pending on Colab, see [docs/reproduction_plan.md](docs/reproduction_plan.md) |
| Online learner (Epic 2): U-Net, fusion, adaptive alpha, online batch, prequential stream, external test, plots, CodeCarbon | done, CPU-tested; real runs pending on Colab |
| Colab notebook, Gradio demo | done; 5-image smoke test passed on a T4 (29 Dec 2026), full runs pending |

## Repository layout

```
src/clinsam/      library code (data, prepare, ... more modules as they are built)
scripts/          command-line entry points (prepare_data.py, ...)
configs/datasets/ one YAML per dataset: where the raw files are, expected counts, official source
configs/experiments/  experiment settings (auxol_repro_samh.yaml so far)
tests/            pytest, CPU only, synthetic data
results/          outputs produced by our code (committed)
docs/             project brief, Review 1 requirements, reproduction plan, learn/ notes
templates/        college document templates
```

## Setup (local, CPU)

```bash
pip install -r requirements-dev.txt
python -m pytest
```

GPU work (SAM 2, SAM-H, online learning) runs on Google Colab, not on a laptop. Open `notebooks/colab_run.ipynb` in Colab and run it top to bottom; it installs everything with one command: `SAM2_BUILD_CUDA=0 pip install -r requirements-gpu.txt` (the file is self-contained; `SAM2_BUILD_CUDA=0` skips an optional CUDA extension).

## SAM baseline (Epic 1)

```bash
# 1. GPU: run frozen SAM 2.1 once per image and cache the box-prompt logits (resumable)
python scripts/cache_sam.py --experiment configs/experiments/sam2_baseline.yaml \
    --data-root /content/drive/MyDrive/clinsam/data --cache-root /content/drive/MyDrive/clinsam/cache
# 2. CPU is enough: score the cached masks
python scripts/run_baseline.py --experiment configs/experiments/sam2_baseline.yaml \
    --data-root /content/drive/MyDrive/clinsam/data --cache-root /content/drive/MyDrive/clinsam/cache
```

The same two commands with `configs/experiments/auxol_repro_samh.yaml` (and `--weights-dir` holding `sam_vit_h_4b8939.pth`) give the SAM-H-alone row for the reproduction. Results go to `results/baseline/`: per-image CSVs, a summary JSON per dataset, and one table per experiment. Metrics are Dice and IoU (threshold 0.5, smoothing 1, as in AuxOL), plain HD (clipped to the image diagonal, as in AuxOL) and HD95. Our HD/HD95 code matches MONAI, the library AuxOL uses (see `tests/test_metrics.py`). "SAM alone" is scored twice per image: the whole mask (as AuxOL reports it, for Table I) and the mask **cut to its boxes** (`box_*` columns), which is what our fused output equals at alpha = 1.

## Online learner (Epic 2)

```bash
# needs the SAM cache from the baseline step; the learner runs on GPU (or slowly on CPU)
python scripts/run_stream.py --experiment configs/experiments/clinsam_stream.yaml \
    --data-root /content/drive/MyDrive/clinsam/data --cache-root /content/drive/MyDrive/clinsam/cache \
    --ckpt-dir /content/drive/MyDrive/clinsam/checkpoints
```

Default learner settings copy the official AuxOL code (`learner: {preset: auxol_code}`); `configs/experiments/clinsam_stream_paper.yaml` runs the paper-text variant as an ablation. Each image is scored before the learner sees its correction. Streams run with seeds 0, 1 and 2, and the U-Net is then frozen and scored on the external test. Outputs go to `results/stream/<experiment>/<stream>/`: per-image CSVs, `summary.json` (mean ± std over seeds), `running_dice.png`, `alpha.png` and `examples.png`. Gains are measured against SAM cut to its boxes (`sambox`, `gain_vs_sambox`), so the crop alone never counts as learning. A stream cut off by a Colab disconnect resumes at the first unfinished seed. CodeCarbon adds one row per stream (and per caching run) to `results/emissions.csv`. The same script with `configs/experiments/auxol_repro_samh.yaml` runs our re-implementation of AuxOL on SAM-H (R2/R3) and writes `vs_table1.csv`.

## Colab notebook

`notebooks/colab_run.ipynb` runs everything in order: Kvasir-SEG and the AuxOL reproduction first, then ISIC 2018 val + test. Data, caches, checkpoints and results live on Google Drive (`MyDrive/clinsam/`), and every step skips work already done, so it can be re-run after a disconnect. Set `LIMIT = 5` in step 2 for a quick dry run. The notebook is generated from `notebooks/make_colab_notebook.py`: edit that file and run it, not the `.ipynb`.

## Demo

```bash
pip install gradio
python app/demo.py --ckpt /content/drive/MyDrive/clinsam/checkpoints/clinsam_sam2/kvasir/seed0.pt \
    --data-root /content/drive/MyDrive/clinsam/data --dataset kvasir \
    --results /content/drive/MyDrive/clinsam/results --share
```

Tab "Segment": pick a dataset image (box from its ground truth) or upload one and type a box; it shows the SAM 2 outline, the ClinSAM-Loop outline and their Dice. Tab "Replay the stream": running Dice and alpha up to any image of a finished stream. The U-Net is frozen in the demo. Step 19 of the notebook starts it on Colab.

## Datasets

Nothing is downloaded by our code. Download each dataset yourself into Google Drive under `MyDrive/clinsam/raw/`, unzip it there, then run `scripts/prepare_data.py`. Sources below were checked on 29 Dec 2026.

**Sprint 1 uses three downloads:** Kvasir-SEG, the PraNet polyp TestDataset and the ISIC 2018 Task 1 validation + test sets. Together they come to about 2.8 GB.

| Dataset | Images | Sprint 1 role | Official source | Access | Put it in `raw/` as |
|---|---|---|---|---|---|
| Kvasir-SEG | 1,000 | stream (SAM 2) | https://datasets.simula.no/kvasir-seg/ · zip: https://datasets.simula.no/downloads/kvasir-seg.zip (~46 MB) | open download (on Colab, `wget` cannot verify the site's certificate chain: use `--no-check-certificate`, then check the size is 46,227,172 bytes) | `kvasir-seg/` (contains `Kvasir-SEG/images`, `Kvasir-SEG/masks`) |
| PraNet polyp TestDataset | 798 (ClinicDB 62, ColonDB 380, ETIS 196, Kvasir 100, CVC-300 60) | AuxOL reproduction; its **62 CVC-ClinicDB images are the external test for the Kvasir stream** | https://github.com/DengPingFan/PraNet (README "TestDataset", Google Drive, 327 MB) | open (Google Drive) | `pranet/TestDataset/<part>/{images,masks}` |
| ISIC 2018 Task 1, validation + test | 100 + 1,000 = 1,100 | stream (SAM 2) | https://challenge.isic-archive.com/data/#2018 | open, direct S3 zips, CC-0 | `isic2018/` (unzip the four zips below side by side) |
| ISIC 2018 Task 1, training | 2,594 | **not used in Sprint 1** (10.4 GB) | same page | open | – |
| CVC-ClinicDB, full | 612 | not needed in Sprint 1 (optional later) | https://polyp.grand-challenge.org/CVCClinicDB/ | manual; terms not confirmed | `cvc-clinicdb/` |
| PH2 | 200 (768×560) | **optional** in Sprint 1 (external test for ISIC) | **unofficial** Kaggle mirror of Mendonça et al., EMBC 2013 [17]: https://www.kaggle.com/datasets/spacesurfer/ph2-dataset. The official ADDI page (https://www.fc.up.pt/addi/ph2%20database.html) is down (404, checked 29 Dec 2026). | Kaggle account; research and educational use only | `ph2/` (unzipped Kaggle archive); prepare with `--config configs/datasets/ph2.yaml`, which checks for 200 images of 768×560 with lesion masks |

ISIC 2018 zip URLs for Sprint 1 (from the challenge page):
- `https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Validation_Input.zip` (228 MB)
- `https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Validation_GroundTruth.zip` (742 KB)
- `https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Test_Input.zip` (2.2 GB)
- `https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Test_GroundTruth.zip` (9 MB)

> **ISIC on Colab (steps 1-3, then 13-19):** nothing to upload. Step 13 downloads the four zips above straight from the ISIC archive to Colab's local disk, checks their sizes and unzips them. Only the prepared data goes to Drive: `MyDrive/clinsam/data/isic2018_valtest/` (images and masks, 2.6 GB). Step 15 writes the SAM 2 cache to `MyDrive/clinsam/cache/sam2.1-hiera-small/isic2018_valtest/` (about 3-4.5 GB), and step 17 saves the U-Net checkpoints to `MyDrive/clinsam/checkpoints/` (3 files, 70 MB each). **Have about 8 GB of free Drive space.** Step 13 checks it and stops early if there isn't enough. Every ISIC mask gives one box (8-connected component, smallest side at least 16 px).

> **ISIC split choice:** Sprint 1 streams the ISIC 2018 **validation + test** images (1,100). They have public ground truth and fit a free 15 GB Google Drive. The training input alone is 10.4 GB. Because SAM 2 is frozen and the U-Net learns online, no training split is needed. PH2 (from the unofficial mirror) is an optional external test for the ISIC stream in Sprint 1. Results on it are labelled as coming from the mirror.

> **CVC-ClinicDB:** the 62 test images in the PraNet TestDataset are the Kvasir stream's external test in Sprint 1, so no separate CVC-ClinicDB download is needed. They are frames from colonoscopy videos, so neighbouring frames look alike and 62 frames count for less than 62 independent images. Treat the external-test number as indicative.

Model weights (downloaded on Colab, not stored in git):
- SAM-H for the reproduction: `sam_vit_h_4b8939.pth` from https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth (~2.4 GB)
- SAM 2.1: `facebook/sam2.1-hiera-small` via Hugging Face (fetched by the `sam2` package)

## Preparing the data

```bash
# all Sprint 1 datasets whose raw folder exists (disabled or missing ones are skipped with a message)
python scripts/prepare_data.py --all \
    --raw-root /content/drive/MyDrive/clinsam/raw \
    --data-root /content/drive/MyDrive/clinsam/data \
    --summary-dir results/data

# or one dataset
python scripts/prepare_data.py --config configs/datasets/kvasir.yaml --raw-root ... --data-root ...
```

Output layout per dataset: `images/` (original files; BMP/TIFF converted to PNG), `masks/*.png` with values 0/1, plus `manifest.csv` and `summary.json`. The script checks image counts against the expected numbers and warns about size mismatches and empty masks.

The PraNet split is written twice: in our layout (`data/pranet_test/<part>/`), and in the layout the official AuxOL code reads (`data/TestDatasets/Polyp/<part>/`, identical image/mask file names, masks 0/255).

Masks are thresholded at 128, because Kvasir masks are JPEG files with grey edges. Box prompts are the tight box of each connected lesion region, one box per lesion.

## References

The base paper and the full reference list are in [docs/project_brief.md](docs/project_brief.md). The base paper PDF is not in this repository (IEEE licence).
