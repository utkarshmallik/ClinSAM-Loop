# ClinSAM-Loop

**Confidence-Aware Learning from Clinician Feedback for Medical Image Segmentation**
B.Tech AI major project, SRM IST Kattankulathur (CINTEL). Students: Utkarsh Mallik, Srishti Mishra. Guide: Dr. M. S. Abirami.

ClinSAM-Loop puts a frozen **SAM 2** next to a small **U-Net** that learns online from every clinician correction. It builds on AuxOL (Huang et al., IEEE TMI 2025). Sprint 1 covers Epic 1 (data pipeline, SAM 2 baseline, AuxOL reproduction with SAM-H) and Epic 2 (the SAM 2 online learner). Confidence-aware case selection, heatmaps, click corrections and the clinician dashboard come in later sprints.

## Status

| Part | State |
|---|---|
| Data pipeline (`src/clinsam/data.py`, `prepare.py`, `scripts/prepare_data.py`) | done, CPU-tested |
| SAM 2 baseline, logits cache, metrics | next |
| AuxOL reproduction (SAM-H, PraNet split) | planned, see [docs/reproduction_plan.md](docs/reproduction_plan.md) |
| Online learner (Epic 2) | planned |
| Colab notebook, Gradio demo | planned |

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

GPU work (SAM 2, SAM-H, online learning) runs on Google Colab, not on a laptop.

## Datasets

Nothing is downloaded by our code. Download each dataset yourself into Google Drive under `MyDrive/clinsam/raw/`, unzip it there, then run `scripts/prepare_data.py`. Sources below were checked on 29 Dec 2026.

| Dataset | Images | Role | Official source | Access | Put it in `raw/` as |
|---|---|---|---|---|---|
| Kvasir-SEG | 1,000 | stream (SAM 2) | https://datasets.simula.no/kvasir-seg/ · zip: https://datasets.simula.no/downloads/kvasir-seg.zip (~46 MB) | open download | `kvasir-seg/` (contains `Kvasir-SEG/images`, `Kvasir-SEG/masks`) |
| CVC-ClinicDB | 612 | external test for Kvasir | https://polyp.grand-challenge.org/CVCClinicDB/ | **manual**: follow the official page; terms not confirmed yet | `cvc-clinicdb/` (with `Original/` + `Ground Truth/`, or `images/` + `masks/`) |
| ISIC 2018 Task 1 | 2,594 train / 100 val / 1,000 test | stream (SAM 2) | https://challenge.isic-archive.com/data/#2018 | open, direct S3 zips, CC-0 | `isic2018/` (unzip the input and ground-truth zips side by side) |
| PH2 | 200 | external test for ISIC | official page moved: the old link https://www.fc.up.pt/addi/ph2%20database.html returns 404 | **manual**: find the current official page or ask the authors; don't use an unchecked mirror | `ph2/` (folders `IMDxxx/IMDxxx_Dermoscopic_Image/`, `IMDxxx/IMDxxx_lesion/`) |
| PraNet polyp TestDataset | 798 (Kvasir 100, ClinicDB 62, ColonDB 380, ETIS 196, CVC-300 60) | AuxOL reproduction | https://github.com/DengPingFan/PraNet (README "TestDataset", Google Drive, 327 MB) | open (Google Drive) | `pranet/TestDataset/<part>/{images,masks}` |

ISIC 2018 zip URLs (from the challenge page):
- `https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Training_Input.zip` (10.4 GB)
- `https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Training_GroundTruth.zip` (26 MB)
- `https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Validation_Input.zip` (228 MB)
- `https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Validation_GroundTruth.zip` (742 KB)
- `https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Test_Input.zip` (2.2 GB)
- `https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Test_GroundTruth.zip` (9 MB)

> **Drive space:** a free Google Drive has 15 GB. The ISIC training input alone is 10.4 GB. Start with Kvasir-SEG and the PraNet TestDataset, and add ISIC test/val before ISIC train.

Model weights (downloaded on Colab, not stored in git):
- SAM-H for the reproduction: `sam_vit_h_4b8939.pth` from https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth (~2.4 GB)
- SAM 2.1: `facebook/sam2.1-hiera-small` via Hugging Face (fetched by the `sam2` package)

## Preparing the data

```bash
# all datasets whose raw folder exists (others are skipped with a message)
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
