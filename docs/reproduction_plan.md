# AuxOL reproduction plan (Epic 1)

**Decision (29 Dec 2026, Utkarsh):** Epic 1 includes a small reproduction of AuxOL [1] with its own backbone (frozen SAM-H) on the polyp test split AuxOL used. SAM 2 stays the main backbone for everything else in ClinSAM-Loop.

**Fallback rule:** if the reproduction has not run successfully by Review 1 (9 Jan 2027), Epic 1 is reported as a **SAM 2 baseline** only, the reproduction moves to Sprint 2, and every document says so plainly. We never claim a reproduction we did not run.

## Target numbers (base paper, Table I, SAM-H, box prompt)

Read from Table I of the base paper (page 3942, rendered and checked by eye). DSC is in %, HD is the Hausdorff distance in pixels.

| Dataset (PraNet test split) | Test images | SAM-H DSC | SAM-H HD | SAM-H + AuxOL DSC | SAM-H + AuxOL HD |
|---|---|---|---|---|---|
| CVC-ClinicDB | 62 | 92.34 | 15.04 | 92.67 | 15.78 |
| CVC-ColonDB | 380 | 89.88 | 27.16 | 93.73 | 17.4 |
| ETIS-LaribPolypDB | 196 | 92.63 | 32.69 | 94.74 | 24.45 |
| **Kvasir** | **100** | **90.34** | **39.79** | **93.00** | **59.64** |
| CVC-300 | 60 | 93.04 | 14.84 | 95.78 | 8.46 |

Image counts are from the PraNet README. **Main comparison: Kvasir.** Success means our DSC is within about 1 point of 90.34 (SAM-H alone) and 93.00 (SAM-H + AuxOL).

## What the official code actually does

Official code: https://github.com/qianxihaoyue/AuxOL (MIT licence, last commit 13 Apr 2025). It is linked from the project page https://sam-auxol.github.io/AuxOL/. We read `main.py`, `tool.py`, `metric.py`, `run.sh` and `Nets/Unet/` on 29 Dec 2026. The paper's `run.sh` SAM block runs `main.py` with `--model_name SAM --prompt bbox --four_channel 1 --nums 32 --dice_percent 1 --interval 1 --bilinear`.

Where the code differs from the paper's text, the reproduction follows **the code**, because the code is what produced Table I. **Our main SAM 2 runs use the code's settings too** (`learner: auxol_code`, decided 29 Dec 2026). The paper-text column is kept as config options (`learner: auxol_paper`) for a later ablation. Our own runs report HD95 next to plain HD.

| Setting | Paper text (`auxol_paper` option) | Official code (our default, `auxol_code`) | Our SAM 2 runs |
|---|---|---|---|
| Stream | "test set of each dataset" | **One stream over all 5 parts in order** ClinicDB → ColonDB → ETIS → Kvasir → CVC-300. U-Net and batch carry over between parts. Files sorted by name, no shuffling. | One dataset per stream, 3 shuffled orders (seeds 0, 1, 2) |
| Online-batch replacement | Replace the lowest-loss sample if the new loss is higher | **FIFO**: drop the oldest when full (k = 32) | code |
| Loss | "e.g., Dice loss" | `structure_loss` = weighted BCE + weighted IoU (PraNet style), on the U-Net output alone | code |
| Crop size | not stated (our paper option: 256) | **128 × 128** | code |
| 4th input channel | SAM's output (our paper option: probability map) | SAM mask **binarised at 0.5**, scaled to 0/255 | code |
| U-Net | U-Net, 17.3M, random init | milesial-style U-Net, `bilinear=True` (17.3M), random init | code; ImageNet encoder optional |
| Optimiser | AdamW, lr 5e-4 | AdamW, lr 5e-4, **weight decay 5e-4** | code |
| Steps per sample | one BP per sample | **one step per box** (crop) | code |
| Adaptive alpha | mean of best alpha over last K = 5 | grid 0.00–1.00 step 0.05, best by Dice vs ground-truth crop; SAM alone for the first 5 crops, then mean of previous 5 best alphas | code |
| Boxes | b-box per object | tight box of each ground-truth connected component; components < 16 px wide or high are dropped | code |
| Image input | – | RGB, no normalisation (`ToTensor` only) | code |
| Dice / IoU | DSC | per image, full resolution, threshold 0.5, `(2I + 1)/(P + G + 1)`, mean over images | code; IoU the same way |
| HD | HD | MONAI `compute_hausdorff_distance` (full HD, **not HD95**), clipped to the image diagonal | plain HD as in the code **and** HD95 |
| Seed | – | 1234, deterministic algorithms on | 0, 1, 2 |

Prediction is prequential in the code. The current crop's U-Net output comes from the same forward pass as the loss, before `optimizer.step()`, and alpha uses only previous samples. So each image is scored before the model learns from it.

**Consequence for "Kvasir test, 100 images":** the paper's Kvasir number comes after the U-Net has already learned from 638 earlier polyp images (ClinicDB, ColonDB, ETIS). A Kvasir-only run starts from a cold U-Net, so it is a different experiment. We therefore run:

- **R1 (main reproduction):** official code, `run.sh` SAM settings, full PraNet TestDataset (all 5 parts, 798 images). Report the Kvasir row, and the other four rows too.
- **R2 (cross-check):** our own implementation in `src/clinsam/` with an `auxol_code` config that copies the table above. Same 5-part stream. It should land close to R1. If it does, our SAM 2 code path is trustworthy.
- **R3 (extra):** both of the above on Kvasir alone (100 images, cold start). Reported as a sensitivity check, not compared with Table I.

If the official code does not run (for example dependency breakage on Colab), R2 becomes the reproduction, and the documents say "our re-implementation of AuxOL".

## Data and weights

- **PraNet split:** `TestDataset` from the PraNet README (Google Drive, 327.2 MB): https://github.com/DengPingFan/PraNet. It has folders `CVC-300, CVC-ClinicDB, CVC-ColonDB, ETIS-LaribPolypDB, Kvasir`. The AuxOL README instead links its own copy on Baidu Pan. We use the PraNet copy, which is reachable from India. The internal folder layout is checked by `scripts/prepare_data.py` after download.
- The official code expects `./TestDatasets/Polyp/<part>/{images,masks}` with **identical file names** for image and mask. `scripts/prepare_data.py --format auxol` writes exactly that.
- **SAM-H checkpoint:** `sam_vit_h_4b8939.pth` (about 2.4 GB) from https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth (link given in the AuxOL README). It fits a Colab T4 for inference.

## Reporting rules
- Only numbers from `results/repro/` produced by our runs go into documents.
- Show our numbers next to Table I and state the differences in setting (GPU, library versions, the PraNet copy of the data).
- If our Kvasir DSC is more than about 1 point away, say so and list likely causes. Do not tune until it matches.

[1] T. Huang et al., "On-the-fly improving segment anything for medical image segmentation using auxiliary online learning," IEEE Trans. Med. Imag., vol. 44, no. 10, Oct. 2025.
