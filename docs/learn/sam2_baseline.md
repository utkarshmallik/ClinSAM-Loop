# The SAM 2 baseline (Epic 1, part 2)

Files: `src/clinsam/sam2_wrapper.py`, `cache.py`, `metrics.py`, `baseline.py`, `scripts/cache_sam.py`, `scripts/run_baseline.py`, `configs/experiments/sam2_baseline.yaml`.

## What it does
It runs SAM 2 on every image, using the lesion's box as the prompt. It saves SAM 2's answer to disk, then scores that answer against the expert outline. The score is our **baseline**: how good SAM 2 is alone, with no learning. Epic 2 must beat it.

The same code also runs **SAM-H**, the original SAM's largest model. We need that for the AuxOL reproduction, because AuxOL's Table I uses SAM-H.

## Why we built it this way
- **SAM 2 is frozen.** We never change its weights, so its answer for an image never changes. We run it once, on Colab's GPU, and save the result (the "cache"). Every later experiment reads the cache. That makes them fast and exactly repeatable, and they even run on a laptop CPU.
- **We save logits, not just the mask.** A logit is SAM's raw score per pixel before it becomes a probability (a sigmoid turns it into 0–1). The fusion step in Epic 2 mixes SAM's logits with the U-Net's logits, so we need them.
- **We measure the same way AuxOL does**, so our numbers can sit next to theirs in a table.

## How it works, step by step
1. **Boxes.** For each image, take one tight box per lesion from the ground-truth mask. Lesions smaller than 16 pixels across are skipped, as in AuxOL's code.
2. **SAM 2 per box.** Give SAM 2 the image once, then ask it once per box. Its answer is a full-image map of logits.
3. **Merge.** Turn each map into probabilities, add them up across boxes, and mark pixels above 0.5 as lesion. That is exactly how AuxOL builds its "SAM alone" mask.
4. **Save.** One small file per image. It holds the boxes, the logits inside each box (stored as 16-bit numbers to save space), and the merged mask. Writing is "atomic": a file is either complete or absent. So if Colab disconnects, re-running just carries on where it stopped.
5. **Score.** Compare the merged mask with the ground truth using four metrics (below). Save a score per image, plus the mean ± standard deviation per dataset.

## The four metrics
- **Dice** = 2 × overlap ÷ (predicted area + true area). It runs from 0 (no overlap) to 1 (perfect). Like AuxOL, we add 1 on top and bottom ("smoothing") so an empty image doesn't divide by zero.
- **IoU** (intersection over union) = overlap ÷ combined area. Always a little lower than Dice.
- **HD** (Hausdorff distance) = the worst boundary error, in pixels. Take the point on one outline farthest from the other outline. Lower is better. AuxOL reports this one.
- **HD95** = the same idea, but using the 95th-percentile distance instead of the single worst point. One stray pixel far away can blow up HD, but not HD95. Most papers report HD95, so we report both.

If the model predicts nothing at all, HD would be infinite. AuxOL caps it at the image's diagonal length, and so do we. We checked our HD and HD95 against MONAI, the library AuxOL uses: they agree to within 0.0001 pixels.

**Made faster for ISIC (2 Jan 2027).** ISIC photos are big (median 7 megapixels, up to 31). The first version measured distances over the whole image, which took about 9 s per mask pair on a 24-megapixel image, and we score 3 masks per image. Now it works only inside the box around both masks, and it finds the nearest outline point with a k-d tree (a search structure over the outline points). The numbers are exactly the same: a test compares the two methods, including masks that touch the image edge. It now takes about 0.6 s per pair. The Kvasir results did not change and were not re-run.

## Where the numbers will come from
Nothing is scored yet. Real results appear once the Colab notebook runs:
- `results/baseline/sam2.1-hiera-small_<dataset>_summary.json` (SAM 2 alone)
- `results/baseline/sam-vit_h_pranet_test_<part>_summary.json` (SAM-H alone, compared with Table I: 90.34 Dice on Kvasir)

Until then every document shows `[PENDING – run notebooks/colab_run.ipynb]`.

## Likely panel questions
1. **Why cache SAM 2 instead of running it every time?** SAM 2 is frozen, so its output never changes. Caching runs the expensive model once. Every online-learning run (3 seeds, ablations) then takes minutes on a CPU, and the inputs are identical across runs, so differences come only from our method.
2. **Why do you prompt SAM with boxes from the ground truth?** It simulates a clinician drawing a box around a lesion they can see. AuxOL and MedSAM use the same setup. The box says where to look; SAM still has to find the outline.
3. **Why report both HD and HD95?** HD is what AuxOL reports, so we need it to compare with Table I. HD95 is more robust to a single stray pixel and is the usual choice in medical segmentation papers.
4. **How do you know the metric code is right?** Unit tests with shapes whose answer we know (a square shifted by 5 pixels has HD = 5), plus a check against MONAI, the library AuxOL used.
5. **Why SAM 2.1 "small" and not the largest model?** It fits a free Colab T4 GPU comfortably and is fast enough to cache all 2,200+ images in one session. The reproduction uses SAM-H only because AuxOL did.
