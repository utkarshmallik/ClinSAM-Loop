# The online learner (Epic 2)

Files: `src/clinsam/unet.py`, `auxol.py`, `stream.py`, `plots.py`, `carbon.py`, `scripts/run_stream.py`, `configs/experiments/clinsam_stream.yaml`.

## What it does
SAM 2 is good at medical images but not perfect, and it never improves because it is frozen. We put a small **U-Net** next to it. After each image, the doctor's correction (in our experiments, the ground truth) teaches the U-Net a little. The final outline mixes SAM 2's answer with the U-Net's answer. As the U-Net gets better, the mix leans more on it. This is AuxOL's method; we run it on SAM 2.

## Why this design
- **We don't retrain SAM 2.** It has hundreds of millions of weights. Updating it on one image at a time is slow and unstable, and it can forget what it knows (the AuxOL paper shows "DirectOL" can collapse). The U-Net has 17.3 million weights, so it is cheap and safe to update.
- **We follow the official AuxOL code's settings.** The code, not the paper text, produced the numbers we compare against. The paper-text version is a switch (`auxol_paper`) for a later comparison.

## How it works, for each new image
For every box (lesion) in the image:
1. **Prepare the input.** Cut the box out of the image and add SAM 2's mask as a 4th channel (image = 3 colour channels + 1 mask channel). Resize to 128 × 128.
2. **Predict first.** The U-Net gives its own outline. We mix the two on logits (raw scores before the sigmoid):
   `final = sigmoid(alpha × SAM + (1 − alpha) × U-Net)`.
   `alpha = 1` means trust SAM only; `alpha = 0` means trust the U-Net only.
3. **Score it now.** This prediction is what we grade. That is the **prequential** protocol: every image is scored *before* the model learns from it, so the model is never graded on something it has already studied.
4. **Learn from the correction.** The crop and its corrected mask join the **online batch**, a memory of the last 32 crops. When it is full, the oldest one leaves. The U-Net takes one training step on all 32. The loss function measures how wrong the U-Net is (a mix of BCE and IoU), and AdamW is the optimiser, with learning rate 0.0005.
5. **Update alpha.** Now that we have the correction, we try alpha = 0, 0.05, …, 1 and find which mix would have scored best. The next box uses the mean of the last 5 best values. The first 5 boxes use SAM alone, because the U-Net hasn't learned anything yet.

After the stream ends, we **freeze** the U-Net and test it on a dataset it has never seen. For Kvasir that is the 62 CVC-ClinicDB images. Alpha stays fixed at its final value and nothing is learned there.

We run every stream 3 times in 3 different random orders (seeds 0, 1, 2) and report mean ± standard deviation. A result has to hold across orders, not depend on a lucky one.

## Two surprises in the official code (we reproduce both)
1. **The "weighted" BCE is not weighted.** The code passes an old-style argument (`reduce='none'`) that PyTorch reads as "average everything". So it uses one plain BCE for the whole batch. We copy that exactly (`structure_code`) and keep the intended weighted version as an option (`structure`).
2. **The U-Net only sees the image inside SAM's mask.** The code resizes the 4-channel crop as an RGBA picture with PIL. PIL treats the 4th channel as transparency, and resizing blacks out every pixel where it is 0. So outside SAM's mask the U-Net sees black. When SAM misses a lesion completely, the U-Net gets an all-black input and cannot learn that case. We copy this too (`crop_resize: pil`); `crop_resize: cv2` turns it off.

Both are checked by tests, including one that compares our loss with a copy of the official function.

## Which "SAM alone" do we compare with?
We save three outlines per image: SAM's whole mask, **SAM cut to its boxes**, and ours. Fusion works on box crops and pastes them back, so even at alpha = 1 (pure SAM) our outline is SAM cut to the boxes. Cutting removes any part of SAM's mask that spilled outside the box, and that alone can raise Dice a little. The Colab smoke test showed this: on the first image alpha was 1, yet ours scored above the whole-mask SAM. So **our gains are measured against SAM cut to its boxes** (`gain_vs_sambox`). The whole-mask number is kept only for comparing with AuxOL's Table I, because that is how AuxOL reports it.

## What gets saved
In `results/stream/<experiment>/<stream>/`:
- `seed0_per_image.csv` and the others: for each image, Dice, IoU, HD and HD95 for SAM (whole mask), SAM cut to its boxes and ours, the gain over SAM cut to its boxes, the U-Net-alone Dice, the alpha used and the loss
- `seedN_summary.json`: written when a seed finishes, so a re-run after a disconnect skips that seed
- `seedN_external_<dataset>.csv`: the frozen-U-Net test
- `summary.json`: means, and mean ± std over the 3 seeds
- figures: `running_dice.png` (running mean Dice along the stream: SAM, SAM cut to boxes, ours), `alpha.png` (alpha over time), `examples.png` (image, ground truth, SAM, SAM cut to boxes, ours; the 3 biggest gains and the biggest loss)
- `results/emissions.csv`: energy and CO2 for each run, from CodeCarbon

The U-Net weights go to Google Drive (`--ckpt-dir`), not GitHub; they are about 70 MB.

## Likely panel questions
1. **Isn't using the ground truth as the correction cheating?** It plays the doctor, as in AuxOL Sec. IV-A, and is only used *after* the image has been scored. A test proves it: if we change the correction for an image, the prediction for that same image doesn't change.
2. **Why not simply fine-tune SAM 2?** It is huge, so updating it one image at a time is slow, and it can forget its general skills or collapse. A small helper network learns quickly and safely, and SAM 2 stays the stable base. When the U-Net is unsure or overfits, alpha moves back towards SAM.
3. **What does alpha tell us?** How much the system trusts each model. It starts at 1 (SAM only) and should drift down as the U-Net learns. If it jumps back up, SAM was better on recent images. The alpha plot shows this.
4. **Couldn't your gain just come from cropping to the box?** No. We compare with SAM cut to the same boxes, which is exactly our output at alpha = 1, so any gain over it comes from the U-Net.
5. **Why the oldest-out batch and this loss, when the paper says something else?** The paper's Table I numbers come from the official code, and the code does it this way. To compare fairly we copy the code. The paper-text version is kept as an ablation.
6. **Why three seeds?** The order of images changes what the U-Net has learned at each point. Three orders show whether a gain is real or a lucky ordering.
