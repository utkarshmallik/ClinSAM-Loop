# ClinSAM-Loop: project brief (as presented at Review 0)

**Title:** ClinSAM-Loop: Confidence-Aware Learning from Clinician Feedback for Medical Image Segmentation
**Base paper:** [1] AuxOL, IEEE Transactions on Medical Imaging, vol. 44, no. 10, Oct. 2025 (PDF in `reference/`).
**SDG:** SDG 3 Good Health and Well-being (Target 3.4); SDG 9 Industry, Innovation and Infrastructure (Target 9.5).

## Abstract
Medical image segmentation means outlining exactly where a lesion is in an image, and it is an early step in detecting skin and colorectal cancer. AI models such as the Segment Anything Model (SAM) can do this automatically, but they often make mistakes on medical images, where lesions are blurry and have unclear edges. When doctors correct these mistakes, the model does not learn from them and repeats the same errors on the next patient. ClinSAM-Loop uses SAM 2 with a small learning network that improves from every doctor correction. It also checks how confident it is in each outline, sends only uncertain cases to the doctor, and shows where the errors are likely to be. The system will be tested on public skin lesion and colon polyp datasets and delivered as a web dashboard for doctors.

## Problem statement
AI segmentation models like SAM often produce inaccurate outlines on medical images because lesions are blurry, low-contrast and irregular in shape. Doctors must correct these outlines, but current models do not learn from the corrections and keep repeating the same mistakes on new patients. They also cannot tell which of their outlines are likely wrong, so doctors have to check every image. Real doctor corrections are quick and imperfect, and current systems do not measure how much of the doctor's time they actually save.

## Research gaps (Review 0 table, with one correction)
| Existing approach | Gap identified | Proposed in ClinSAM-Loop |
|---|---|---|
| Online learning from corrections (AuxOL [1]) | Selective correction is triggered by ground-truth Dice (< 0.85), which is unavailable in a clinic | Confidence score from SAM 2 vs auxiliary U-Net disagreement selects cases without ground truth |
| Corrections are full masks; imperfection tested only by uniform 5–10% erosion/dilation [1] | Real corrections are a few quick clicks, and every correction is treated as equally reliable | Click-based correction simulation with noise-aware online updates [15] |
| Uncertainty estimation used offline [12], [13] | Not used to guide clinicians inside an online learning loop | Uncertainty heatmap shows clinicians where to correct |
| Accuracy-only evaluation (Dice, HD) [1], [5] | Clinician workload is not quantified | Measure correction clicks (NoC@90) and review rate over time |
| Online SAM learning validated on endoscopy, ultrasound, histology, OCT [1] | Dermoscopy (skin cancer) is untested | Evaluate on ISIC 2018 with PH2 as an unseen external test |

Note: the Review 0 slide said AuxOL used "exact ground-truth masks". AuxOL Sec. IV-E actually tests 5% and 10% erosion/dilation, so use the corrected wording in row 2 everywhere from now on.

## Research objectives = epics
1. **Epic 1 – Baseline and data pipeline:** reproduce AuxOL with its own backbone (frozen SAM-H, box prompts) on the PraNet polyp test split it used. Target: Kvasir Dice within about 1 point of the Table I value for SAM-H + AuxOL, **93.00** (SAM-H alone: 90.34). Then build the SAM 2 baseline on Kvasir-SEG, CVC-ClinicDB and ISIC 2018 (validation + test), and extend to ISIC 2018 (Dice of 90% or higher). See `docs/reproduction_plan.md`. If the reproduction is not done by 9 Jan 2027, Epic 1 is reported as the SAM 2 baseline only and the reproduction moves to Sprint 2.
2. **Epic 2 – SAM 2 online learner:** SAM 2 + auxiliary U-Net with adaptive fusion and online batch, improving over frozen SAM 2.
3. **Epic 3 – Confidence-aware case selection:** flag at least 80% of poor masks (Dice below 85%) using confidence alone, sending fewer than half of images for review.
4. **Epic 4 – Imperfect feedback and clinician effort:** guide corrections with an uncertainty heatmap and cut correction clicks (NoC@90) by at least 20%; learn from imperfect and partial feedback.
5. **Epic 5 – Validation and dashboard:** Dice drop of 5 points or less on PH2 and CVC-ClinicDB; web dashboard where a clinician uploads, corrects and watches the model improve.

**Sprint 1 (to 9 Jan 2027): Epic 1 and Epic 2.** Sprint 2 (to Review 2, ~Mar 2027): Epics 3 and 4. Sprint 3 (to Review 3, ~Apr 2027): Epic 5, full validation, paper submission.

## Key ideas the student must be able to explain
- **Ground truth** = the expert's correct outline in the dataset. In our experiments it plays the doctor (the correction) and is used for grading. The system never uses it to decide anything.
- **Confidence score (Sprint 2)** = Dice overlap between the SAM 2 outline and the U-Net outline: 2 × overlap ÷ (A + B). At or above a threshold (start at 0.85) → accept; below → send to the doctor. Disagreement pixels form the heatmap.
- **Cold start:** at first the U-Net is untrained, so nearly everything is sent for review; the review rate should fall as it learns.
- **How we differ from AuxOL:** confidence from model agreement instead of ground-truth Dice; click corrections with noise-aware learning; clinician-effort metrics; SAM 2; skin lesions added.

## Datasets
| Dataset | Area | Images | Role |
|---|---|---|---|
| ISIC 2018 Task 1 [16] | Skin lesions (dermoscopy) | 2,594 train + 100 val + 1,000 test | Stream (Sprint 1: val + test, 1,100 images) |
| PH2 [17] | Skin lesions, 768×560, Hospital Pedro Hispano, Portugal | 200 | External test (optional in Sprint 1, from an unofficial Kaggle mirror; official page offline) |
| Kvasir-SEG [18] | Colon polyps, 332×487 to 1920×1072, Vestre Viken, Norway | 1,000 | Stream |
| CVC-ClinicDB [19] | Colon polyps, 384×288, 31 sequences / 23 patients | 612 | External test (Sprint 1: the 62-image PraNet test subset) |

## Metrics
Dice, IoU, HD (as AuxOL reports it) and HD95; later NoC@90 (clicks to reach 90% Dice), review rate, slipped-through rate (bad outlines wrongly accepted).

## AuxOL facts (checked against the paper)
- 8 datasets, 4 modalities: polyps (ClinicDB, ColonDB, ETIS, Kvasir, CVC-300), GlaS histology, BUSI ultrasound, RETOUCH OCT fluid.
- SAM-H (641.1M) and MedSAM (93.7M) frozen; U-Net auxiliary model (17.3M), random init.
- Fusion `sigmoid(alpha*s + (1-alpha)*u)`; adaptive alpha = mean of the best alpha over the last K=5 samples.
- Online batch k=32. The paper text says lowest-loss replacement and suggests a Dice loss. The official code (https://github.com/qianxihaoyue/AuxOL) instead uses **oldest-out (FIFO) replacement** and **weighted BCE + weighted IoU** (`structure_loss`), with 128×128 crops, SAM's mask binarised at 0.5 as the 4th U-Net channel, and plain HD (not HD95). AdamW, lr 0.0005, weight decay 0.0005. **We follow the code**, because it produced Table I. The paper-text version is kept as a config option for an ablation. Full comparison: `docs/reproduction_plan.md`.
- The official code streams all five polyp test sets in one run (ClinicDB → ColonDB → ETIS → Kvasir → CVC-300), so the U-Net has already seen 638 images when it reaches Kvasir.
- With box prompts, SAM's output is concatenated to the U-Net input.
- Selective feedback experiment uses ground-truth Dice < 0.85 to choose which samples get corrected.
- Future work the paper states: pseudo-labelling / self-supervised learning instead of human feedback.

## References (IEEE)
Also cite the original SAM (A. Kirillov et al., "Segment anything," ICCV 2023) and SAM 2 (N. Ravi et al., "SAM 2: Segment anything in images and videos," ICLR 2025) in the article. The Review 0 deck cited [2] and [3] for SAM/SAM 2, which are SAM-based papers, not the original model papers.

[1] T. Huang, T. Zhou, W. Xie, S. Wang, Q. Dou, and Y. Zhang, "On-the-fly improving segment anything for medical image segmentation using auxiliary online learning," IEEE Trans. Med. Imag., vol. 44, no. 10, Oct. 2025, doi: 10.1109/TMI.2025.3548985.
[2] M. M. Rahman, M. Munir, D. Jha, U. Bagci, and R. Marculescu, "PP-SAM: Perturbed prompts for robust adaption of segment anything model for polyp segmentation," in Proc. CVPRW, 2024, pp. 4989–4995.
[3] M. Yin, F. Wang, X. Ye, Y. Meng, and Z. Fu, "Memory-augmented SAM2 for training-free surgical video segmentation," in Proc. MICCAI, LNCS 15969, 2025, pp. 328–337.
[4] X. Wei, J. Cao, Y. Jin, M. Lu, G. Wang, and S. Zhang, "I-MedSAM: Implicit medical image segmentation with segment anything," in Proc. ECCV, 2024, doi: 10.1007/978-3-031-72684-2_6.
[5] T. Chen et al., "SAM-Adapter: Adapting segment anything in underperformed scenes," in Proc. ICCVW, 2023.
[6] M. Peivandi, J. Zhang, M. Lu, C. Li, D. Zhu, and Z. Kou, "Evaluation of the segment anything model (SAM) for brain tumor segmentation," in Proc. IEEE ISBI, 2024, doi: 10.1109/ISBI56570.2024.10635848.
[7] Y. Peng, M. Feng, Z. Zhai, and Z. Zheng, "PDLFBR-Net: Partial decoder localization and foreground-background refinement network for polyp segmentation," IEEE Access, vol. 12, pp. 114280–114294, 2024, doi: 10.1109/ACCESS.2024.3445428.
[8] S. Hao et al., "MEFP-Net: A dual-encoding multi-scale edge feature perception network for skin lesion segmentation," IEEE Access, vol. 12, pp. 140039–140052, 2024, doi: 10.1109/ACCESS.2024.3467678.
[9] K. Sofiiuk, I. A. Petrov, and A. Konushin, "Reviving iterative training with mask guidance for interactive segmentation," in Proc. IEEE ICIP, 2022.
[10] T. Kontogianni, M. Gygli, J. Uijlings, and V. Ferrari, "Continuous adaptation for interactive object segmentation by learning from corrections," in Proc. ECCV, 2020.
[11] L. Yang, Y. Zhang, J. Chen, S. Zhang, and D. Z. Chen, "Suggestive annotation: A deep active learning framework for biomedical image segmentation," in Proc. MICCAI, LNCS 10435, 2017, pp. 399–407.
[12] B. Lakshminarayanan, A. Pritzel, and C. Blundell, "Simple and scalable predictive uncertainty estimation using deep ensembles," in Proc. NeurIPS, vol. 30, 2017.
[13] G. Deng et al., "SAM-U: Multi-box prompts triggered uncertainty estimation for reliable SAM in medical image," in Proc. MICCAI Workshops, LNCS 14394, 2023, pp. 368–377.
[14] Q. Wang, O. Fink, L. Van Gool, and D. Dai, "Continual test-time domain adaptation," in Proc. CVPR, 2022, pp. 7201–7211.
[15] H. Zhu, J. Shi, and J. Wu, "Pick-and-learn: Automatic quality evaluation for noisy-labeled image segmentation," in Proc. MICCAI, LNCS 11769, 2019.
[16] N. Codella et al., "Skin lesion analysis toward melanoma detection 2018: A challenge hosted by the International Skin Imaging Collaboration (ISIC)," arXiv:1902.03368, 2019.
[17] T. Mendonça et al., "PH2 – A dermoscopic image database for research and benchmarking," in Proc. IEEE EMBC, 2013, pp. 5437–5440.
[18] D. Jha et al., "Kvasir-SEG: A segmented polyp dataset," in Proc. MMM, 2020, pp. 451–462.
[19] J. Bernal et al., "WM-DOVA maps for accurate polyp highlighting in colonoscopy: Validation vs. saliency maps from physicians," Comput. Med. Imag. Graph., vol. 43, pp. 99–111, 2015.
[20] World Health Organization, "Colorectal cancer," Fact sheet. [Online]. Available: https://www.who.int/news-room/fact-sheets/detail/colorectal-cancer
