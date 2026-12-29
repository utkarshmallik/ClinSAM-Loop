# The architecture (HLD) in 5 minutes

Figures: `docs/review1/figures/fig1_hld.png` (HLD), `fig2_lld.png` (LLD). Full document: `docs/review1/05_Architecture_Document.docx`.

## 1. The one-sentence version
A frozen SAM 2 makes a first outline from a box, a small U-Net learns from every correction, and the two are mixed with a weight α that moves towards the U-Net as it gets better.

## 2. Three layers (read Figure 1 top to bottom)
1. **Data layer.** Datasets → one layout (images/, masks with 0/1) → one box per lesion → frozen SAM 2 runs **once** per image → its logits are saved to disk (the cache).
   *Why cache?* SAM 2 is the slow part. With a cache, every online-learning experiment (3 seeds, ablations) reuses the same SAM output, so it is fast and exactly repeatable.
2. **Model layer.** The online learner (`auxol.py` + `unet.py`). For each box: crop → U-Net → fuse with SAM → predict. Then it learns from the correction. In Sprint 1 the correction is the ground-truth mask, which plays the doctor (same as AuxOL).
3. **Evaluation layer.** The stream runner scores every image **before** learning from it (prequential), runs 3 orders, then freezes the U-Net and tests on an unseen dataset. Results go to `results/`; the demo reads them.

## 3. The style: modular monolith
- One Python package, split into modules that each do one job, run as one process.
- **Why not microservices / serverless / event-driven?** The learning loop is strictly ordered (image t+1 needs the weights after image t), there is one GPU, two people and 12 days. A distributed design adds network copies and ordering problems and gives us nothing back.
- **When would we change?** If the Sprint 3 dashboard has many clinicians at once, each correction could become an event in a queue (event-driven). The learner would not need to change inside.

## 4. The LLD in six steps (one box, Figure 2)
1. Crop the box; input = RGB + SAM's mask (binarised at 0.5) → 128×128.
2. Add (crop, correction) to a batch of 32; when full, drop the oldest.
3. U-Net forward on the batch; keep this crop's output `u` (before the update).
4. Loss (BCE + weighted IoU) → one AdamW step.
5. Best α for this box = the α in 0, 0.05 … 1 whose mix scores the highest Dice against the correction.
6. Predict with α = mean of the **previous** 5 best α (SAM alone for the first 5 boxes).
So a prediction never uses its own correction. That is what keeps the evaluation fair.

## 5. Where it runs (Figure 8)
Laptop (write and test code on CPU) → GitHub → Colab T4 (runs everything) ↔ Google Drive (data, cache, results persist) → results copied back to the repo and committed.

## Panel questions
- **Q: Why freeze SAM 2 instead of fine-tuning it?**
  A: Fine-tuning a big model on every correction is slow and can make it forget what it knew. A small U-Net is cheap to train online, and α decides how much to trust it.
- **Q: Isn't using the ground truth as the correction cheating?**
  A: It is used only **after** the image is scored, and it plays the doctor, as in AuxOL. Sprint 2 replaces it with noisy click corrections.
- **Q: Why compare against "SAM cut to boxes" and not plain SAM?**
  A: Our output only exists inside the boxes. At α = 1 it equals SAM cut to boxes, so that comparison isolates what the U-Net adds. Plain SAM is kept for the AuxOL Table I comparison.
- **Q: Why a monolith? Isn't that old-fashioned?**
  A: For one GPU and a strictly ordered loop it is the simplest correct design. We compared all four styles in Table 1 of the architecture document.
- **Q: What happens if Colab disconnects?**
  A: Cache files are written atomically, and finished seeds are saved, so re-running skips everything already done.
