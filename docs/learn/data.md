# The data pipeline (Epic 1, part 1)

Files: `src/clinsam/data.py`, `src/clinsam/prepare.py`, `scripts/prepare_data.py`, `configs/datasets/*.yaml`.

## What it does
It takes the five datasets as you download them and turns them into one tidy shape. Each dataset becomes a folder with `images/` and `masks/`. Every mask is 0 for background and 1 for lesion. It also works out the **box prompt** for each lesion. The box is what we give SAM to say "segment the thing in here".

## Why we need it
Every dataset ships in a different format:
- Kvasir-SEG masks are JPEG files.
- CVC-ClinicDB uses TIFF files in folders called `Original` and `Ground Truth`.
- ISIC names its masks `..._segmentation.png`.
- PH2 hides each image three folders deep as BMP files.

If every later module had to handle all of this, bugs would creep in everywhere. So we clean the data once, check it, and everything after that reads the same simple format.

## How it works, step by step
1. **Find pairs.** For each dataset we know the folder pattern (a "spec"). The code finds every image and its matching mask by file name. For example, it strips `_segmentation` from ISIC mask names so they match the image names.
2. **Read the image** as RGB, 8-bit (values 0–255). Grey or 4-channel images are converted to RGB.
3. **Binarise the mask.** Pixels of 128 or more become 1, the rest 0. This matters for Kvasir: JPEG compression blurs the mask edges into grey values like 37 or 201, and the threshold cleans them.
4. **Check.** Image and mask must be the same size, or the sample is skipped with a warning. The image count is compared with the official number (for example 1,000 for Kvasir-SEG). Empty masks are reported.
5. **Write** the clean files, plus `manifest.csv` (size, number of lesions and lesion area per image) and `summary.json` (counts and warnings).
6. **Boxes.** `boxes_from_mask` finds each separate lesion region (a "connected component": pixels that touch, diagonals included). It draws the tightest box around each one. Some Kvasir images have two or three polyps, so they get two or three boxes.
7. **Box jitter** (for later). `jitter_box` shifts a box by 5% left or right and up or down, like a doctor drawing the box a little off. AuxOL tests this in Sec. IV-F.

## The AuxOL reproduction twist
To compare fairly with the base paper, we also prepare the **PraNet polyp test split**. That's the exact set of test images AuxOL used: 100 Kvasir, 62 ClinicDB, 380 ColonDB, 196 ETIS and 60 CVC-300. We write it twice:
- in our own layout, for our code;
- in the layout the **official AuxOL code** expects, so we can run their code unchanged. That means PNG files, the mask with the same file name as the image, and mask values 0/255.

While reading their code we found that AuxOL learns over all five polyp sets **in one long stream**. So its Kvasir score comes after the U-Net has already seen 638 other polyp images. That's why we run all five parts in the same order, not Kvasir alone. Details: `docs/reproduction_plan.md`.

## Words you might be asked about
- **Ground truth:** the expert's correct outline. In our experiments it plays the doctor's correction and is used for scoring.
- **Box prompt:** the rectangle we give SAM. We take it from the ground truth, as AuxOL does, to simulate a doctor drawing a box.
- **Connected component:** one blob of touching lesion pixels.
- **Exclusive end:** a box `(10, 5, 30, 20)` covers columns 10–29 and rows 5–19, so the crop is `image[5:20, 10:30]`.

## Likely panel questions
1. **Why threshold masks at 128?** Kvasir masks are JPEGs, so their edges hold in-between grey values. 128 is the middle of 0–255. It gives a clean 0/1 mask, and the official AuxOL code does the same (it keeps values above 127).
2. **Why one box per lesion instead of one box for the whole image?** A box around two separate polyps would also contain the healthy tissue between them. SAM then often segments the wrong thing. AuxOL also uses one prompt per object.
3. **Isn't using the ground truth to make the box cheating?** It simulates a clinician drawing a box around a lesion they can see. That's the standard setup in AuxOL and MedSAM. The box only says where to look, not the outline. The outline still comes from the model.
4. **How do you know the data was converted correctly?** The tests build small fake datasets in each format, including noisy JPEG masks. They check the counts, the mask values, the file-name matching and the boxes. On the real data, `summary.json` compares our counts with the official counts and lists any warnings.
5. **Why prepare the PraNet split as well?** AuxOL's Table I numbers come from that exact split. If we used different images, our numbers couldn't be compared with the paper's.
