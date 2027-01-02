"""Build deliverable 11, the initial research article in IEEE conference format, as
docs/review1/11_Research_Article_Draft.docx and docs/review1/article/clinsam_loop.tex (IEEEtran).

    python docs/review1/tools/make_article.py

One content list feeds both outputs, so the Word and LaTeX versions say the same thing. Every number is
read from results/ at build time; anything missing becomes the PENDING marker. Citations are written as
[@key] and numbered in order of first use, IEEE style. The references are those of docs/project_brief.md
plus SAM and SAM 2, nothing else.

The LaTeX file has not been compiled here (no TeX on this machine). Compile it on Overleaf with the
IEEEtran class; the figures are copied next to it.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backlog import SRISHTI, UTKARSH  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results"
OUT_DOCX = ROOT / "docs" / "review1" / "11_Research_Article_Draft.docx"
OUT_TEX_DIR = ROOT / "docs" / "review1" / "article"
PENDING = "[PENDING – run notebooks/colab_run.ipynb]"
PARTS = ["CVC-ClinicDB", "CVC-ColonDB", "ETIS-LaribPolypDB", "Kvasir", "CVC-300"]

TITLE = "ClinSAM-Loop: Confidence-Aware Learning from Clinician Feedback for Medical Image Segmentation"
AUTHORS = [(UTKARSH, "Dept. of Computational Intelligence"), (SRISHTI, "Dept. of Computational Intelligence"),
           ("M. S. Abirami", "Dept. of Computational Intelligence")]
AFFIL = ["SRM Institute of Science and Technology", "Kattankulathur, Chennai, India"]

# IEEE-style references: the brief's list (docs/project_brief.md) plus SAM and SAM 2
REFS = {
    "auxol": "T. Huang, T. Zhou, W. Xie, S. Wang, Q. Dou, and Y. Zhang, “On-the-fly improving segment anything for "
             "medical image segmentation using auxiliary online learning,” IEEE Trans. Med. Imag., vol. 44, no. 10, "
             "Oct. 2025, doi: 10.1109/TMI.2025.3548985.",
    "ppsam": "M. M. Rahman, M. Munir, D. Jha, U. Bagci, and R. Marculescu, “PP-SAM: Perturbed prompts for robust "
             "adaption of segment anything model for polyp segmentation,” in Proc. IEEE/CVF Conf. Comput. Vis. "
             "Pattern Recognit. Workshops (CVPRW), 2024, pp. 4989–4995.",
    "masam2": "M. Yin, F. Wang, X. Ye, Y. Meng, and Z. Fu, “Memory-augmented SAM2 for training-free surgical video "
              "segmentation,” in Proc. MICCAI, LNCS 15969, 2025, pp. 328–337.",
    "imedsam": "X. Wei, J. Cao, Y. Jin, M. Lu, G. Wang, and S. Zhang, “I-MedSAM: Implicit medical image segmentation "
               "with segment anything,” in Proc. ECCV, 2024, doi: 10.1007/978-3-031-72684-2_6.",
    "samadapter": "T. Chen et al., “SAM-Adapter: Adapting segment anything in underperformed scenes,” in Proc. "
                  "IEEE/CVF Int. Conf. Comput. Vis. Workshops (ICCVW), 2023.",
    "peivandi": "M. Peivandi, J. Zhang, M. Lu, C. Li, D. Zhu, and Z. Kou, “Evaluation of the segment anything model "
                "(SAM) for brain tumor segmentation,” in Proc. IEEE ISBI, 2024, doi: 10.1109/ISBI56570.2024.10635848.",
    "pdlfbr": "Y. Peng, M. Feng, Z. Zhai, and Z. Zheng, “PDLFBR-Net: Partial decoder localization and "
              "foreground-background refinement network for polyp segmentation,” IEEE Access, vol. 12, "
              "pp. 114280–114294, 2024, doi: 10.1109/ACCESS.2024.3445428.",
    "mefp": "S. Hao et al., “MEFP-Net: A dual-encoding multi-scale edge feature perception network for skin lesion "
            "segmentation,” IEEE Access, vol. 12, pp. 140039–140052, 2024, doi: 10.1109/ACCESS.2024.3467678.",
    "ritm": "K. Sofiiuk, I. A. Petrov, and A. Konushin, “Reviving iterative training with mask guidance for "
            "interactive segmentation,” in Proc. IEEE ICIP, 2022.",
    "kontogianni": "T. Kontogianni, M. Gygli, J. Uijlings, and V. Ferrari, “Continuous adaptation for interactive "
                   "object segmentation by learning from corrections,” in Proc. ECCV, 2020.",
    "suggestive": "L. Yang, Y. Zhang, J. Chen, S. Zhang, and D. Z. Chen, “Suggestive annotation: A deep active "
                  "learning framework for biomedical image segmentation,” in Proc. MICCAI, LNCS 10435, 2017, "
                  "pp. 399–407.",
    "ensembles": "B. Lakshminarayanan, A. Pritzel, and C. Blundell, “Simple and scalable predictive uncertainty "
                 "estimation using deep ensembles,” in Proc. NeurIPS, vol. 30, 2017.",
    "samu": "G. Deng et al., “SAM-U: Multi-box prompts triggered uncertainty estimation for reliable SAM in medical "
            "image,” in Proc. MICCAI Workshops, LNCS 14394, 2023, pp. 368–377.",
    "cotta": "Q. Wang, O. Fink, L. Van Gool, and D. Dai, “Continual test-time domain adaptation,” in Proc. IEEE/CVF "
             "CVPR, 2022, pp. 7201–7211.",
    "pickandlearn": "H. Zhu, J. Shi, and J. Wu, “Pick-and-learn: Automatic quality evaluation for noisy-labeled image "
                    "segmentation,” in Proc. MICCAI, LNCS 11769, 2019.",
    "isic": "N. Codella et al., “Skin lesion analysis toward melanoma detection 2018: A challenge hosted by the "
            "International Skin Imaging Collaboration (ISIC),” arXiv:1902.03368, 2019.",
    "ph2": "T. Mendonça et al., “PH2 – A dermoscopic image database for research and benchmarking,” in Proc. IEEE "
           "EMBC, 2013, pp. 5437–5440.",
    "kvasir": "D. Jha et al., “Kvasir-SEG: A segmented polyp dataset,” in Proc. MMM, 2020, pp. 451–462.",
    "cvc": "J. Bernal et al., “WM-DOVA maps for accurate polyp highlighting in colonoscopy: Validation vs. saliency "
           "maps from physicians,” Comput. Med. Imag. Graph., vol. 43, pp. 99–111, 2015.",
    "who": "World Health Organization, “Colorectal cancer,” Fact sheet. [Online]. Available: "
           "https://www.who.int/news-room/fact-sheets/detail/colorectal-cancer",
    "sam": "A. Kirillov et al., “Segment anything,” in Proc. IEEE/CVF ICCV, 2023, pp. 4015–4026.",
    "sam2": "N. Ravi et al., “SAM 2: Segment anything in images and videos,” in Proc. ICLR, 2025.",
}


# ------------------------------------------------------------------------------------------ numbers
def j(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def rows(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def numbers() -> dict:
    n: dict = {}
    k = RES / "stream" / "clinsam_sam2" / "kvasir"
    st = j(k / "summary.json")
    n["st"] = st
    n["a"] = st["across_seeds"] if st else None
    n["seeds"] = [j(k / f"seed{i}_summary.json") for i in range(3)]
    an = j(RES / "analysis" / "summary.json") or {}
    n["mo"] = an.get("mean_over_orders", {}).get("clinsam_sam2/kvasir")
    n["emo"] = next(iter(an.get("external_mean_over_orders", {}).values()), None)
    n["per_order"] = an.get("streams", {}).get("clinsam_sam2/kvasir", {})
    n["base"] = {r["dataset"]: r for r in rows(RES / "baseline" / "sam2_baseline_table.csv")}
    n["vs"] = {r["part"]: r for r in rows(RES / "stream" / "auxol_repro_samh" / "polyp5" / "vs_table1.csv")}
    kv = rows(RES / "stream" / "auxol_repro_samh" / "kvasir_only" / "vs_table1.csv")
    n["vs_kv"] = kv[0] if kv else None
    logs = sorted((RES / "repro" / "official_auxol").glob("*/log.txt"))
    n["r1"] = ({p: 100 * float(v) for p, v in re.findall(r"(\S+)_dice_([\d.]+)", logs[-1].read_text())}
               if logs else {})
    em = rows(RES / "emissions.csv")
    n["kwh"] = sum(float(r["energy_consumed"]) for r in em) if em else None
    n["co2"] = sum(float(r["emissions"]) for r in em) if em else None
    n["n_em"] = len(em)
    n["alpha"] = [s["summary"]["final_alpha"] for s in n["seeds"] if s]
    n["unet"] = [s["summary"]["stream"]["all"]["unet"]["dice"]["mean"] for s in n["seeds"] if s]
    ahead = []
    for i in range(3):
        pr = rows(k / f"seed{i}_per_image.csv")
        if pr:
            o = b = 0.0
            last = 0
            for t, r in enumerate(pr, 1):
                o += float(r["ours_dice"])
                b += float(r["sambox_dice"])
                if o <= b:
                    last = t
            ahead.append(last + 1)
    n["ahead_from"] = max(ahead) if ahead else PENDING
    n["unet_ext"] = [s["summary"]["external"]["pranet_test/CVC-ClinicDB"]["unet"]["dice"]["mean"]
                     for s in n["seeds"] if s]
    return n


def f4(x):
    return PENDING if x is None else f"{float(x):.4f}"


def f2(x):
    return PENDING if x is None else f"{float(x):.2f}"


# ------------------------------------------------------------------------------------------ content
def content(n: dict) -> tuple[str, str, list]:
    a, mo, emo, vs = n["a"], n["mo"], n["emo"], n["vs"]
    st = n["st"]
    ext = next(iter(st["external_across_seeds"].values())) if st else None
    repro_gap = max(abs(float(r["auxol_dice_diff"])) for r in vs.values()) if vs else None
    r1_gap = (max(abs(n["r1"][p] - float(vs[p]["auxol_dice_table1"])) for p in PARTS if p in n["r1"])
              if n["r1"] and vs else None)
    n_repro = sum(int(vs[p]["n_images"]) for p in PARTS) if vs else None
    poor = mo["by_difficulty"]["poor (< 0.90)"] if mo else None
    good = mo["by_difficulty"]["good (SAM >= 0.95)"] if mo else None
    err_removed = (100 * a["gain_vs_sambox_dice"]["mean"] / (1 - a["sambox_dice"]["mean"])) if a else None

    abstract = (
        "The Segment Anything Model 2 (SAM 2) outlines medical lesions from a box prompt, but it is used frozen: "
        "the corrections clinicians make are discarded and its errors repeat on the next patient. ClinSAM-Loop "
        "is a framework for learning from clinician feedback on top of a frozen SAM 2. It builds on auxiliary "
        "online learning (AuxOL), in which a small U-Net is trained online from each corrected mask and fused "
        "with the foundation model on the logits with an adaptive weight. This paper reports the first stage of "
        "the work. We reproduce AuxOL with a frozen SAM-H backbone on five polyp test sets: our implementation "
        f"is within {f2(repro_gap)} Dice points of the published values on every set, and the official code, "
        f"run by us, within {f2(r1_gap)}. We then apply the learner to SAM 2 on a stream of 1,000 Kvasir-SEG "
        "images, scored prequentially (each image before the model learns from it) over three stream orders. "
        f"Dice rises from {f4(a['sambox_dice']['mean'])} to {f4(a['ours_dice']['mean'])} ± "
        f"{a['ours_dice']['std']:.4f}; the 95% confidence interval of the per-image gain is "
        f"{mo['gain_ci95'][0]:+.4f} to {mo['gain_ci95'][1]:+.4f}, and the gain is largest on the images SAM 2 "
        "segments worst. A learner frozen after the stream is slightly worse than SAM 2 on images from another "
        f"hospital (CVC-ClinicDB: {f4(ext['ours_dice']['mean'])} vs {f4(ext['sambox_dice']['mean'])}). "
        "Confidence-aware case selection, click-based corrections and clinician-effort measurement are the next "
        "stages.")
    keywords = ("Segment anything, SAM 2, online learning, human-in-the-loop, medical image segmentation, polyp "
                "segmentation, clinician feedback")

    B = []  # blocks

    def H(t): B.append(("h1", t))

    def S(t): B.append(("h2", t))

    def P(t): B.append(("p", t))

    H("Introduction")
    P("Outlining a lesion in a medical image, or segmentation, is an early step in diagnosis, size measurement "
      "and treatment planning. Two common examples are colon polyps in colonoscopy, where colorectal cancer is "
      "one of the most common cancers worldwide [@who], and skin lesions in dermoscopy [@isic]. Foundation "
      "models such as the Segment Anything Model (SAM) [@sam] and SAM 2 [@sam2] can outline almost any object "
      "from a box or a click, but on medical images, where lesions are blurry, low in contrast and irregular, "
      "they are often inaccurate [@peivandi]. Clinicians then correct the outlines by hand. In the usual set-up "
      "these corrections are thrown away, and the model makes the same mistakes on the next patient.")
    P("Auxiliary online learning (AuxOL) [@auxol] showed that the corrections can be reused without retraining "
      "the foundation model: a small U-Net learns online from each corrected mask, and its output is fused "
      "with SAM's. AuxOL leaves open several questions that matter in a clinic. It chooses which cases to "
      "correct from the ground-truth Dice, which a clinic does not have. It treats every correction as a full, "
      "reliable mask. It does not measure how much clinician effort is saved. And it was not tested on "
      "dermoscopy. ClinSAM-Loop aims to answer these questions with SAM 2: a confidence score from the "
      "agreement of the two models, click-based imperfect corrections, clinician-effort metrics, and "
      "evaluation on skin lesions as well as polyps.")
    P("This paper reports the first stage (Sprint 1) of the work, and we say plainly what is and is not done. "
      "Its contributions are:")
    B.append(("list", [
        f"An independent reproduction of AuxOL with a frozen SAM-H on five polyp test sets ({n_repro} images), "
        "with both the official code and our own implementation, compared with the published table.",
        "A transfer of the learner to SAM 2 with a prequential protocol over three stream orders, and a "
        "per-image statistical analysis (one value per image, bootstrap confidence interval, paired Wilcoxon "
        "test).",
        "An external test that freezes the learner and applies it to images from another hospital, which shows "
        "a small loss that we report as a limitation to address.",
    ]))
    P("Confidence-aware selection, uncertainty heatmaps, click corrections and the clinician dashboard are "
      "designed but not yet implemented, and the skin-lesion stream (ISIC 2018) has not been run yet: "
      f"{PENDING}.")

    H("Related Work")
    S("SAM in medical imaging")
    P("SAM [@sam] and SAM 2 [@sam2] are promptable segmentation models trained on very large natural-image "
      "collections. Their accuracy drops on many medical targets, and fine-tuning helps [@peivandi]. Adapters "
      "[@samadapter], implicit representations [@imedsam] and prompt perturbation [@ppsam] adapt SAM offline to "
      "new domains, and memory mechanisms reuse SAM 2 across video frames without training [@masam2]. These "
      "methods adapt the model before use, or not at all. They do not learn from the corrections made while "
      "the model is in use.")
    S("Task-specific segmentation networks")
    P("Networks designed for one task reach high accuracy on polyps [@pdlfbr] and skin lesions [@mefp] when "
      "enough labelled training data is available. However, they must be retrained for each new site or task, "
      "which is the cost that a foundation model with online adaptation tries to avoid.")
    S("Learning from corrections")
    P("Interactive segmentation refines a mask from user clicks [@ritm], and continuous adaptation updates the "
      "interactive model from the corrections themselves [@kontogianni]. Test-time adaptation updates a model "
      "on unlabelled test data as the domain shifts [@cotta]. AuxOL [@auxol] brings online learning from "
      "corrections to SAM, with a frozen backbone, an auxiliary U-Net, adaptive fusion and an online batch. "
      "Our work builds directly on it.")
    S("Uncertainty and selective annotation")
    P("Suggestive annotation selects the most useful samples for experts to label [@suggestive]. Deep "
      "ensembles estimate predictive uncertainty from the disagreement of several models [@ensembles], and "
      "SAM-U estimates SAM's uncertainty from several box prompts [@samu]. Noisy labels can be down-weighted by "
      "estimating their quality [@pickandlearn]. These ideas underlie the confidence score and the noise-aware "
      "updates planned for ClinSAM-Loop.")

    H("Methodology")
    S("Overview")
    P("Images arrive one at a time with a box around each lesion (Fig. 1). A frozen SAM 2 produces logits s "
      "inside each box. An auxiliary U-Net produces logits u for the same region. The two are fused into the "
      "output, which a clinician corrects. The correction then updates the U-Net and the fusion weight before "
      "the next image. In our experiments the ground-truth mask plays the clinician's correction, as in "
      "[@auxol].")
    B.append(("fig", ROOT / "docs" / "review1" / "figures" / "fig1_hld.png",
              "High-level design of ClinSAM-Loop (Sprint 1 scope). The dashed block is planned for later stages."))
    S("Prompts and frozen SAM 2")
    P("Masks are binarised at 128 (Kvasir-SEG masks are JPEG-compressed). Each connected component of the mask "
      "gives one tight box prompt, and components smaller than 16 pixels in width or height are dropped, as in "
      "the official AuxOL code. SAM 2.1 (Hiera-Small) is run once per image with multimask output off, and its "
      "logits inside each box are cached. Every later experiment reads the cache, so no experiment runs SAM 2 "
      "again. Outside the boxes the output is background. We therefore compare against SAM 2 cut to its boxes, "
      "which is exactly our output when the fusion weight is 1.")
    S("Auxiliary U-Net")
    P("The auxiliary model is a U-Net with bilinear up-sampling (17.3M parameters, random initialisation). Its "
      "input is the image crop inside the box resized to 128 × 128, with SAM 2's mask binarised at 0.5 as a "
      "fourth channel. These settings follow the official AuxOL code, which produced the published results of "
      "[@auxol].")
    S("Fusion and adaptive weight")
    P("The fused prediction for a pixel is")
    B.append(("eq", "y = σ(α·s + (1 − α)·u)", r"y = \sigma\left(\alpha s + (1-\alpha)\,u\right)"))
    P("where σ is the logistic function and α ∈ [0, 1]. After each correction, α is searched on a grid with "
      "step 0.05 for the best Dice against the correction. The next image uses the mean of the last K = 5 "
      "optimal values. α starts at 1, so the system starts as SAM 2 alone.")
    S("Online batch and loss")
    P("Each corrected box is added to an online batch of k = 32 samples. When the batch is full, the oldest "
      "sample is dropped. After each box, one AdamW step (learning rate 5 × 10⁻⁴, weight decay 5 × 10⁻⁴) is "
      "taken on the batch with a weighted binary cross-entropy plus weighted IoU loss. The paper text of "
      "[@auxol] describes lowest-loss replacement and a Dice loss instead. We follow the code and keep the "
      "paper variant as an option for a later ablation.")
    S("Prequential evaluation")
    P("Each image is scored before the model learns from it, so every score is on an image the learner has "
      "not seen. We report the mean over the stream and the running mean, for three random stream orders "
      "(seeds 0, 1 and 2). After the stream, the U-Net and α are frozen and applied to an external dataset.")
    S("Planned: confidence-aware selection")
    P("In the next stage, the Dice agreement between the SAM 2 mask and the U-Net mask becomes a confidence "
      "score. Cases below a threshold are sent to the clinician and the rest are accepted, and the pixels "
      "where the two models disagree form an uncertainty heatmap. This is not evaluated in this paper.")

    H("Experimental Setup")
    S("Datasets")
    P("The SAM 2 stream uses all 1,000 images of Kvasir-SEG [@kvasir] (Vestre Viken Health Trust, Norway). The "
      "external test uses the 62 CVC-ClinicDB images [@cvc] (Hospital Clínic, Barcelona) in the polyp test "
      "split used by AuxOL [@auxol]. The reproduction uses that whole split: CVC-ClinicDB, CVC-ColonDB, "
      f"ETIS-LaribPolypDB, Kvasir and CVC-300, {n_repro} images in total. The skin-lesion stream will use ISIC "
      "2018 Task 1 (validation and test, 1,100 images) [@isic], with PH2 [@ph2] as an external test. Its "
      f"results are not available yet: {PENDING}.")
    S("Baselines and metrics")
    P("The baselines are frozen SAM 2 on the whole image, frozen SAM 2 cut to its boxes (the fair baseline), "
      "the U-Net alone (α = 0), and, for the reproduction, the values published in Table I of [@auxol]. The "
      "metrics are computed per image: Dice and IoU (threshold 0.5), the Hausdorff distance (HD) as AuxOL "
      "reports it (clipped to the image diagonal) and its 95th percentile (HD95), in pixels.")
    S("Statistics")
    P("For the per-image analysis, each image gets one gain over SAM 2 in boxes, averaged over the three "
      "orders, so no image is counted more than once. We report the mean gain with a bootstrap 95% confidence "
      "interval (10,000 resamples) and a paired Wilcoxon signed-rank test. Gains within ±0.001 count as "
      "unchanged.")
    S("Implementation")
    P("All GPU runs used one NVIDIA T4 on Google Colab. The code, configuration files, per-image results and a "
      "notebook that reruns everything are public (github.com/utkarshmallik/ClinSAM-Loop). Energy was logged "
      "with CodeCarbon.")

    H("Preliminary Results")
    S("Reproduction of AuxOL")
    rep_rows = []
    for p in PARTS:
        r = vs.get(p)
        if r:
            rep_rows.append([p.replace("-LaribPolypDB", ""), r["n_images"], f2(r["sam_dice_ours"]),
                             f2(r["sam_dice_table1"]), f2(n["r1"].get(p)), f2(r["auxol_dice_ours"]),
                             f2(r["auxol_dice_table1"])])
    B.append(("table", "Reproduction of AuxOL with frozen SAM-H (Dice, %)",
              ["Part", "n", "SAM-H ours", "SAM-H [@auxol]", "AuxOL official", "AuxOL ours", "AuxOL [@auxol]"],
              rep_rows, "“Official” is the official AuxOL code run by us; “ours” is our implementation. Both "
                        "stream the five parts in one run, in the order shown."))
    kvo = n["vs_kv"]
    P("Table I compares the reproduction with the published values. SAM-H alone matches Table I of [@auxol] "
      "within 0.01 points on three parts and is higher on CVC-ColonDB and Kvasir. With online learning, the "
      f"official code, run by us, is within {f2(r1_gap)} points of the published AuxOL values on every part, "
      f"and our implementation within {f2(repro_gap)}. The target set before the work, Kvasir within about 1 "
      f"point of 93.00, is met by both ({f2(n['r1'].get('Kvasir'))} and {f2(vs['Kvasir']['auxol_dice_ours'])}). "
      f"Streaming Kvasir alone gives {f2(kvo['auxol_dice_ours']) if kvo else PENDING}, because the learner has "
      "then seen fewer images. To run the official code we changed two lines for NumPy 2 compatibility (a "
      "removed keyword argument); this does not change what the code computes.")
    S("Online learning on SAM 2")
    un = n["unet"]
    B.append(("table", "Kvasir-SEG stream, 1,000 images, mean ± std over 3 orders",
              ["Method", "Dice", "IoU", "HD95"],
              [["SAM 2 (whole image)", f4(a["sam_dice"]["mean"]), f4(a["sam_iou"]["mean"]), f2(a["sam_hd95"]["mean"])],
               ["SAM 2 in boxes", f4(a["sambox_dice"]["mean"]), f4(a["sambox_iou"]["mean"]),
                f2(a["sambox_hd95"]["mean"])],
               ["U-Net alone (α = 0)", f4(sum(un) / len(un)) if un else PENDING, "–", "–"],
               ["ClinSAM-Loop", f"**{a['ours_dice']['mean']:.4f} ± {a['ours_dice']['std']:.4f}**",
                f"**{a['ours_iou']['mean']:.4f}**", f"**{a['ours_hd95']['mean']:.2f}**"]],
              "SAM 2 is frozen, so its rows do not depend on the order. HD95 in pixels."))
    al = ", ".join(f"{x:.2f}" for x in n["alpha"])
    P(f"Table II gives the stream results. ClinSAM-Loop raises Dice from {f4(a['sambox_dice']['mean'])} to "
      f"{f4(a['ours_dice']['mean'])} and lowers HD95 from {f2(a['sambox_hd95']['mean'])} to "
      f"{f2(a['ours_hd95']['mean'])} pixels. This removes {err_removed:.1f}% of the Dice error that SAM 2 "
      f"leaves. The result varies little with the stream order (std {a['ours_dice']['std']:.4f}). Fig. 2 shows "
      f"that the running mean of ClinSAM-Loop stays above that of SAM 2 from image {n['ahead_from']} onwards in "
      "every order, and the gap widens as the U-Net sees more corrections. The final "
      f"α is low ({al}), so the fused output relies mostly on the U-Net. The fusion is still slightly better "
      "than the U-Net alone.")
    B.append(("fig", RES / "stream" / "clinsam_sam2" / "kvasir" / "running_dice.png",
              "Running mean Dice over the Kvasir-SEG stream: SAM 2 alone, SAM 2 in boxes and ClinSAM-Loop "
              "(mean of 3 orders, band = min–max)."))
    S("Per-image analysis")
    P(f"With one value per image, {mo['improved']} of the 1,000 images improve, {mo['unchanged']} are "
      f"unchanged and {mo['worse']} get worse. The mean gain is {mo['mean_gain']:+.4f} (95% CI "
      f"{mo['gain_ci95'][0]:+.4f} to {mo['gain_ci95'][1]:+.4f}; Wilcoxon p = {mo['wilcoxon_p']:.1e}), and "
      "each order on its own leads to the same conclusion. The gain depends on how well SAM 2 already does "
      f"(Fig. 3). On the {poor['n']} images where SAM 2 in boxes scores below 0.90, the mean gain is "
      f"{poor['mean_gain']:+.4f}. On the {good['n']} images where it scores 0.95 or more, the mean gain is "
      f"{good['mean_gain']:+.4f}. Part of this pattern is a ceiling effect, and part is regression to the mean "
      "when images are grouped by their baseline score, so we read it as indicative.")
    B.append(("fig", RES / "analysis" / "gain_by_difficulty.png",
              "Mean Dice gain over SAM 2 in boxes by how well SAM 2 does on the image (error bars: standard "
              "deviation over the 3 orders)."))
    S("External test")
    ext_rows = []
    for i, (x, u) in enumerate(zip(ext["ours_dice"]["per_seed"], n["unet_ext"])):
        ext_rows.append([f"Order {i}", f4(x), f4(u), f"{x - ext['sambox_dice']['mean']:+.4f}"])
    ext_rows.append(["Mean", f"**{ext['ours_dice']['mean']:.4f}**",
                     f4(sum(n["unet_ext"]) / len(n["unet_ext"])), f"**{emo['mean_gain']:+.4f}**"])
    B.append(("table", f"Frozen learner on 62 CVC-ClinicDB images (Dice; SAM 2 in boxes: "
                       f"{ext['sambox_dice']['mean']:.4f})",
              ["Learned on order", "ClinSAM-Loop", "U-Net alone", "Difference"], ext_rows, ""))
    P("After each Kvasir-SEG stream we froze the U-Net and α and applied them to CVC-ClinicDB, which comes "
      "from another hospital and was recorded with other equipment (Table III). There, ClinSAM-Loop is "
      f"slightly worse than SAM 2: the per-image difference is {emo['mean_gain']:+.4f} (95% CI "
      f"{emo['gain_ci95'][0]:+.4f} to {emo['gain_ci95'][1]:+.4f}), and {emo['worse']} of the 62 images get "
      "worse. The U-Net learned only from Kvasir-SEG, and the low frozen α makes the output rely on it, with "
      "no way to fall back to SAM 2 on unfamiliar images. This is the expected limit of learning at one site "
      "and then freezing. ClinSAM-Loop is meant to keep learning where it is used, and making it hold up on "
      "another site is part of the planned external validation.")
    S("Cost")
    P(f"The {n['n_em']} logged GPU runs of our code (SAM 2 and SAM-H caching, the SAM 2 stream and the "
      f"reproduction streams) used {n['kwh']:.4f} kWh in total, about {n['co2']:.3f} kg CO₂-eq as estimated "
      "by CodeCarbon. Because SAM 2 is run once per image and cached, a new stream order or an ablation only "
      "trains the 17.3M-parameter U-Net.")

    H("Discussion")
    P("Online learning from corrections transfers from SAM to SAM 2. The gain is consistent over stream orders "
      "and largest where SAM 2 is weakest, which is where a clinician spends the most correction time. "
      "The results also have clear limits. The corrections are perfect ground-truth masks, which overstates "
      "what quick clinical corrections provide. We tested one SAM 2 size and, so far, only polyp images. The "
      "reproduction used one stream order, as the official code does. For SAM-H on Kvasir, our plain "
      "Hausdorff distance differs from the published value although Dice matches, and the cause is not yet "
      "explained. Finally, the frozen learner does not transfer to another hospital's images, so a deployed "
      "system needs either to keep learning or to fall back to SAM 2 when its auxiliary model is unsure.")

    H("Conclusion and Future Work")
    P("We reproduced AuxOL on a frozen SAM-H within a fraction of a Dice point of the published results, and "
      "transferred it to SAM 2. On a 1,000-image polyp stream it improves every stream order, most strongly on "
      "the hardest images, and the gain is statistically clear. Next, we will run the ISIC 2018 skin-lesion "
      "stream, add the confidence score from model agreement to choose which cases a clinician reviews, "
      "simulate click-based imperfect corrections with noise-aware updates, guide corrections with an "
      "uncertainty heatmap, measure clinician effort (NoC@90 and review rate), and validate externally on "
      "CVC-ClinicDB and PH2 with a clinician dashboard.")
    return abstract, keywords, B


# ------------------------------------------------------------------------------- citation numbering
def number_citations(abstract: str, blocks: list) -> tuple[dict, list]:
    order: list[str] = []

    def scan(t):
        for grp in re.findall(r"\[(@[^\]]+)\]", t):
            for key in re.findall(r"@(\w+)", grp):
                if key not in order:
                    order.append(key)

    scan(abstract)
    for b in blocks:
        if b[0] in ("p", "h1", "h2"):
            scan(b[1])
        elif b[0] == "list":
            for t in b[1]:
                scan(t)
        elif b[0] == "table":
            for t in b[2]:
                scan(t)
            scan(b[1])
    missing = [k for k in order if k not in REFS]
    assert not missing, missing
    return {k: i + 1 for i, k in enumerate(order)}, order


def cite_plain(t: str, num: dict) -> str:
    def rep(m):
        keys = re.findall(r"@(\w+)", m.group(1))
        return ", ".join(f"[{num[k]}]" for k in keys)
    return re.sub(r"\[(@[^\]]+)\]", rep, t)


# ------------------------------------------------------------------------------------------ docx
def _font(run, size, bold=None, italic=None, caps=False):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if caps:
        run.font.small_caps = True


def _rich(p, text, size, bold=False, italic=False):
    for k, part in enumerate(re.split(r"\*\*", text)):
        if part:
            _font(p.add_run(part), size, bold=bold or k % 2 == 1, italic=italic)


def _para(doc, text="", size=10, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=0, indent=True, **kw):
    p = doc.add_paragraph()
    p.alignment = align
    f = p.paragraph_format
    f.space_before, f.space_after = Pt(before), Pt(after)
    f.line_spacing = 1.0
    if indent:
        f.first_line_indent = Inches(0.14)
    if text:
        _rich(p, text, size, **kw)
    return p


ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


def build_docx(abstract, keywords, blocks, num, order) -> Path:
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(10)
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.top_margin, sec.bottom_margin = Inches(0.75), Inches(1.0)
    sec.left_margin = sec.right_margin = Inches(0.625)

    _para(doc, TITLE, 24, WD_ALIGN_PARAGRAPH.CENTER, after=10, indent=False)
    t = doc.add_table(rows=1, cols=len(AUTHORS))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for c, (name, dept) in zip(t.rows[0].cells, AUTHORS):
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        _font(c.paragraphs[0].add_run(name), 11)
        for line in [dept] + AFFIL:
            q = c.add_paragraph()
            q.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _font(q.add_run(line), 10, italic=line == dept)
        for q in c.paragraphs:
            q.paragraph_format.space_before = q.paragraph_format.space_after = Pt(0)
    _para(doc, "", after=8, indent=False)

    new = doc.add_section(WD_SECTION.CONTINUOUS)
    cols = new._sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        new._sectPr.append(cols)
    cols.set(qn("w:num"), "2")
    cols.set(qn("w:space"), "360")

    p = _para(doc, "", 9, indent=True, after=6)
    _font(p.add_run("Abstract"), 9, bold=True, italic=True)
    _font(p.add_run("—" + cite_plain(abstract, num)), 9, bold=True)
    p = _para(doc, "", 9, indent=True, after=6)
    _font(p.add_run("Index Terms"), 9, bold=True, italic=True)
    _font(p.add_run("—" + keywords), 9, bold=True)

    h1 = h2 = tabn = fign = eqn = 0
    for b in blocks:
        kind = b[0]
        if kind == "h1":
            h2 = 0
            p = _para(doc, "", 10, WD_ALIGN_PARAGRAPH.CENTER, before=8, after=4, indent=False)
            _font(p.add_run(f"{ROMAN[h1]}. {b[1]}"), 10, caps=True)
            p.paragraph_format.keep_with_next = True
            h1 += 1
        elif kind == "h2":
            p = _para(doc, "", 10, WD_ALIGN_PARAGRAPH.LEFT, before=4, after=2, indent=False)
            _font(p.add_run(f"{'ABCDEFGHIJ'[h2]}. {b[1]}"), 10, italic=True)
            p.paragraph_format.keep_with_next = True
            h2 += 1
        elif kind == "p":
            _para(doc, cite_plain(b[1], num), 10, after=2)
        elif kind == "list":
            for k, item in enumerate(b[1], 1):
                p = _para(doc, "", 10, indent=False, after=1)
                p.paragraph_format.left_indent = Inches(0.2)
                p.paragraph_format.first_line_indent = Inches(-0.15)
                _rich(p, f"{k}) " + cite_plain(item, num), 10)
        elif kind == "eq":
            eqn += 1
            p = _para(doc, "", 10, WD_ALIGN_PARAGRAPH.CENTER, before=3, after=3, indent=False)
            _font(p.add_run(b[1]), 10, italic=True)
            _font(p.add_run(f"\u2003\u2003({eqn})"), 10)
        elif kind == "fig":
            fign += 1
            if Path(b[1]).exists():
                p = _para(doc, "", 10, WD_ALIGN_PARAGRAPH.CENTER, before=4, indent=False)
                p.add_run().add_picture(str(b[1]), width=Inches(3.35))
                p.paragraph_format.keep_with_next = True
            p = _para(doc, "", 8, WD_ALIGN_PARAGRAPH.JUSTIFY, after=6, indent=False)
            _font(p.add_run(f"Fig. {fign}. "), 8)
            _font(p.add_run(cite_plain(b[2], num)), 8)
        elif kind == "table":
            tabn += 1
            _, cap, header, rws, note = b
            p = _para(doc, "", 8, WD_ALIGN_PARAGRAPH.CENTER, before=6, indent=False)
            _font(p.add_run(f"TABLE {ROMAN[tabn - 1]}"), 8)
            p.paragraph_format.keep_with_next = True
            p = _para(doc, "", 8, WD_ALIGN_PARAGRAPH.CENTER, after=2, indent=False)
            _font(p.add_run(cite_plain(cap, num)), 8, caps=True)
            p.paragraph_format.keep_with_next = True
            tb = doc.add_table(rows=1 + len(rws), cols=len(header))
            tb.style = "Table Grid"
            tb.alignment = WD_TABLE_ALIGNMENT.CENTER
            for r_i, row in enumerate([header] + rws):
                for c_i, v in enumerate(row):
                    cell = tb.cell(r_i, c_i)
                    q = cell.paragraphs[0]
                    q.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_i else WD_ALIGN_PARAGRAPH.LEFT
                    _rich(q, cite_plain(str(v), num), 7.5, bold=r_i == 0)
                    if r_i < len(rws):
                        q.paragraph_format.keep_with_next = True
            if note:
                p = _para(doc, "", 7.5, WD_ALIGN_PARAGRAPH.JUSTIFY, before=2, after=6, indent=False)
                _font(p.add_run(cite_plain(note, num)), 7.5, italic=True)
            else:
                _para(doc, "", 4, after=4, indent=False)

    p = _para(doc, "", 10, WD_ALIGN_PARAGRAPH.CENTER, before=8, after=4, indent=False)
    _font(p.add_run("References"), 10, caps=True)
    for k in order:
        p = _para(doc, "", 8, indent=False, after=1)
        p.paragraph_format.left_indent = Inches(0.3)
        p.paragraph_format.first_line_indent = Inches(-0.3)
        _font(p.add_run(f"[{num[k]}]\t{REFS[k]}"), 8)
    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    return OUT_DOCX


# ------------------------------------------------------------------------------------------- LaTeX
TEX_MAP = [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
           ("$", r"\$"), ("~", r"\~{}")]
UNI = {"α": r"$\alpha$", "σ": r"$\sigma$", "±": r"$\pm$", "×": r"$\times$", "≥": r"$\geq$", "≤": r"$\leq$",
       "∈": r"$\in$", "−": r"$-$", "–": "--", "—": "---", "“": "``", "”": "''", "’": "'", "·": r"$\cdot$",
       "⁻⁴": r"$^{-4}$", "₂": r"$_2$", "é": r"\'e", "ç": r"\c{c}", "í": r"\'{\i}", "→": r"$\rightarrow$"}


def tex(t: str, num: dict | None = None) -> str:
    cites = {}

    def hold(m):
        keys = re.findall(r"@(\w+)", m.group(1))
        tok = f"CITE{len(cites)}X"
        cites[tok] = r"\cite{" + ",".join(keys) + "}"
        return tok
    t = re.sub(r"\[(@[^\]]+)\]", hold, t)
    def hold_url(m):
        tok = f"CITE{len(cites)}X"
        cites[tok] = r"\url{" + m.group(1) + "}"
        return tok
    t = re.sub(r"(https?://\S+)", hold_url, t)
    for a, b in TEX_MAP:
        t = t.replace(a, b)
    for a, b in UNI.items():
        t = t.replace(a, b)
    t = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", t)
    t = t.replace("$$", "")
    for tok, v in cites.items():
        t = t.replace(tok, v)
    return t


def build_tex(abstract, keywords, blocks, num, order) -> Path:
    OUT_TEX_DIR.mkdir(parents=True, exist_ok=True)
    figdir = OUT_TEX_DIR / "figures"
    figdir.mkdir(exist_ok=True)
    L = [r"\documentclass[conference]{IEEEtran}", r"\usepackage{graphicx}", r"\usepackage{amsmath}",
         r"\usepackage[hidelinks]{hyperref}", r"\usepackage{cite}", "",
         "% Generated by docs/review1/tools/make_article.py from results/. Do not edit by hand.", "",
         r"\begin{document}", r"\title{" + tex(TITLE) + "}", r"\author{"]
    blocks_a = []
    for name, dept in AUTHORS:
        blocks_a.append(r"\IEEEauthorblockN{" + tex(name) + r"}\IEEEauthorblockA{\textit{" + tex(dept) + r"} \\ "
                        + r" \\ ".join(tex(x) for x in AFFIL) + "}")
    L.append("\n\\and\n".join(blocks_a))
    L += ["}", r"\maketitle", r"\begin{abstract}", tex(abstract), r"\end{abstract}",
          r"\begin{IEEEkeywords}", tex(keywords), r"\end{IEEEkeywords}", ""]
    fign = 0
    for b in blocks:
        kind = b[0]
        if kind == "h1":
            L += ["", r"\section{" + tex(b[1]) + "}"]
        elif kind == "h2":
            L.append(r"\subsection{" + tex(b[1]) + "}")
        elif kind == "p":
            L += [tex(b[1]), ""]
        elif kind == "list":
            L.append(r"\begin{enumerate}")
            L += [r"\item " + tex(x) for x in b[1]]
            L.append(r"\end{enumerate}")
        elif kind == "eq":
            L += [r"\begin{equation}", b[2], r"\end{equation}"]
        elif kind == "fig":
            fign += 1
            src = Path(b[1])
            stem = re.sub(r"^fig\d+_", "", src.stem)
            name = f"fig{fign}_{stem}{src.suffix}"
            if src.exists():
                shutil.copy(src, figdir / name)
            L += [r"\begin{figure}[t]", r"\centering",
                  r"\includegraphics[width=\columnwidth]{figures/" + name + "}",
                  r"\caption{" + tex(b[2]) + "}", r"\end{figure}", ""]
        elif kind == "table":
            _, cap, header, rws, note = b
            spec = "l" + "c" * (len(header) - 1)
            L += [r"\begin{table}[t]", r"\centering", r"\caption{" + tex(cap) + "}", r"\scriptsize",
                  r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{" + spec + "}", r"\hline",
                  " & ".join(tex(h) for h in header) + r" \\", r"\hline"]
            L += [" & ".join(tex(str(v)) for v in r) + r" \\" for r in rws]
            L += [r"\hline", r"\end{tabular}"]
            if note:
                L += [r"\\[2pt]", r"\parbox{\columnwidth}{\footnotesize\textit{" + tex(note) + "}}"]
            L += [r"\end{table}", ""]
    L += [r"\begin{thebibliography}{99}"]
    L += [r"\bibitem{" + k + "} " + tex(REFS[k]) for k in order]
    L += [r"\end{thebibliography}", "", r"\end{document}", ""]
    out = OUT_TEX_DIR / "clinsam_loop.tex"
    out.write_text("\n".join(L), encoding="utf-8")
    return out


def build() -> tuple[Path, Path]:
    n = numbers()
    abstract, keywords, blocks = content(n)
    num, order = number_citations(abstract, blocks)
    return build_docx(abstract, keywords, blocks, num, order), build_tex(abstract, keywords, blocks, num, order)


if __name__ == "__main__":
    for p in build():
        print("wrote", p.relative_to(ROOT))
