# Testing and result analysis (deliverable 8), in 5 minutes

## What it is
Two files:
- `docs/review1/08_Functional_Test_Cases.xlsx` answers one question: does each feature do what its user story promised?
- `docs/review1/08_Result_Analysis.docx` answers another: what do the numbers mean, compared with the baselines and the paper?

## Two kinds of test case
1. **Automated tests.** There are 88 of them, written with pytest, and they run on a laptop CPU in about a minute. They use tiny synthetic images and a fake ("mocked") SAM, so they check the *logic* without a GPU. Examples:
   - Dice of identical masks is 1.
   - Our Hausdorff distance matches the MONAI library.
   - The prediction for an image never sees that image's own correction.
2. **Experiment checks.** These read the files the Colab run wrote in `results/` and compare them with the acceptance criteria. Examples:
   - Kvasir-SEG gave 1,000 pairs.
   - Our AuxOL is within 1 Dice point of Table I on Kvasir.

Nobody types the "Actual Output" or "Status" columns. `make_test_cases.py` fills them from the pytest report and from `results/`. If a file is missing, the status is **Not run**. It's never a guess.

## Status words
- **Pass:** the expected output was met.
- **Pass (see note):** met, but with something the panel should know. Examples: the official AuxOL code needed a one-line NumPy fix, or the external test is slightly worse than SAM 2.
- **Partial:** done for some datasets. The SAM 2 baseline is missing ISIC.
- **Not run:** ISIC, the live demo, and PH2 (optional).

## The result analysis, step by step
1. **Fair baseline.** We compare against *SAM 2 cut to its boxes*, because that is exactly what our system outputs at alpha = 1. Any gain is then due to learning, not to the cropping.
2. **Mean ± std over 3 stream orders.** This shows the result doesn't depend on which images come first (std 0.0007).
3. **Per image.** We count the images that improved and the images that got worse. Each image gets **one** gain, averaged over the 3 orders. If we pooled the orders, every image would count 3 times, and the test would look stronger than it is. We also add:
   - a **bootstrap 95% confidence interval**: resample the 1,000 gains 10,000 times and see where the mean falls;
   - a **Wilcoxon signed-rank test**: a paired test that doesn't assume the gains are normally distributed.
4. **By difficulty.** The gain is biggest where SAM 2 is weakest. That's partly a ceiling effect: an image already at 0.97 can't gain much. So we call it indicative.
5. **External test.** After the stream, the learner is frozen and tested on unseen CVC-ClinicDB. It's slightly worse there, which gives us the motivation for Sprint 2.
6. **Threats to validity.** These are the honest limits:
   - the corrections are perfect (ground truth);
   - only one SAM 2 size was tested;
   - only polyp images so far.

## Regenerate
```
python -m pytest -q --junitxml=results/tests/pytest_junit.xml
python scripts/analyse_results.py
python docs/review1/tools/make_test_cases.py
python docs/review1/tools/make_result_analysis.py
```

## Panel questions
1. **Why compare with "SAM 2 cut to boxes" and not plain SAM 2?** Our output at alpha = 1 *is* SAM 2 cut to boxes. Comparing with it isolates the effect of online learning. Against plain SAM 2 the gain would look slightly bigger, and that wouldn't be fair.
2. **How do you know a gain of 0.0092 isn't noise?** It's positive in all 3 stream orders. We give each image one gain, averaged over the 3 orders, so no image counts twice. On those 1,000 values the 95% confidence interval is +0.0081 to +0.0103, above zero, and the paired Wilcoxon test gives p far below 0.001.
3. **Why did the external test get worse?** The U-Net learned only from Kvasir-SEG (a hospital in Norway), then we froze it and applied it to CVC-ClinicDB (a hospital in Barcelona). Alpha is frozen at a low value, so the output leans on that U-Net, and nothing lets it fall back to SAM 2 on unfamiliar images. The drop is small (−0.0057 Dice) but real, and we report it. Making the learner hold up at another site is the external-validation objective of Epic 5, in Sprint 3.
4. **Did you change the official AuxOL code?** Only two lines, in `metric.py`. `np.reshape(x, newshape=...)` became `np.reshape(x, ...)` because NumPy 2 removed that keyword. The result is the same, and the diff is saved as `patch.txt`.
5. **Why are some tests skipped?** Two tests need torchvision and Gradio, which are installed on Colab, not on the laptop. Everything else (86 tests) passes on the CPU.
