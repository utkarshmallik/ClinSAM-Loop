"""Writes notebooks/colab_run.ipynb. Edit the cells here, then run: python notebooks/make_colab_notebook.py

Keeping the notebook as Python source makes it easy to review in git and to test (tests/test_notebook.py).
"""

from __future__ import annotations

import json
from pathlib import Path

CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("markdown", text.strip("\n")))


def code(text: str) -> None:
    CELLS.append(("code", text.strip("\n")))


md("""
# ClinSAM-Loop: Sprint 1 runs on Colab

Runs everything for Review 1 on a Colab **T4 GPU** (Runtime → Change runtime type → T4 GPU), in this order:

| # | Step | Rough time on a T4 |
|---|---|---|
| 1–3 | GPU check, Google Drive, code + install | 5 min (every session) |
| 4 | Kvasir-SEG: download + prepare | 3 min (once) |
| 5 | PraNet TestDataset (AuxOL's split): download + prepare | 5 min (once) |
| 6 | SAM-H checkpoint (2.4 GB) to Drive | 3 min (once) |
| 7 | SAM 2.1-small cache: Kvasir + CVC-ClinicDB (1,062 images) | 10–20 min |
| 8 | SAM 2 baseline: Kvasir + CVC-ClinicDB | 5 min |
| 9 | ClinSAM-Loop stream on Kvasir, 3 orders + CVC-ClinicDB external test | 30–60 min |
| 10 | Reproduction: SAM-H cache on the 5 PraNet parts (798 images) + SAM-H baseline | 25–45 min |
| 11 | Reproduction R2 + R3: our AuxOL implementation on SAM-H | 15–30 min |
| 12 | Reproduction R1: the official AuxOL code | 30–60 min |
| 13 | ISIC 2018 val + test (1,100 images): download + prepare | 15–25 min (once) |
| 14 | PH2 (optional, unofficial Kaggle mirror) | 5 min |
| 15 | SAM 2 cache on ISIC (+ PH2) | 20–40 min |
| 16 | SAM 2 baseline on all datasets | 10 min |
| 17 | ClinSAM-Loop stream on ISIC, 3 orders | 1.5–3 h |
| 18 | Results summary + zip for download | 2 min |
| 19 | Demo (Gradio) | runs until stopped |

The times are **rough guesses** scaled from the 5-image smoke test (29 Dec 2026). Each step prints its real
time; note those for the report. A free Colab session can stop after a few hours, so plan **two sessions**:
steps 1–12 (Kvasir + reproduction), then 1–3 and 13–19 (ISIC).

**Re-running is safe.** Data, SAM caches, finished stream orders and results all live on Google Drive under
`MyDrive/clinsam/`. Each step skips what is already done, so after a disconnect: reconnect, run steps 1–3,
then continue where it stopped. Drive space needed: roughly 10 GB (the ISIC cache is the largest part;
step 2 prints the free space).

**Honesty rule:** every number in our documents must come from the files this notebook writes to
`MyDrive/clinsam/results/`. Copy that folder into the repo's `results/` and commit it (step 18).
""")

code("""
# 1. GPU check
import subprocess, torch
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout)
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> T4 GPU, then run again"
""")

code("""
# 2. Google Drive, folders and helpers
import os, json, time, glob, shutil, subprocess
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")

# LIMIT = 5 runs every step on 5 images only (a quick dry run) and writes to results_smoke/.
# Keep None for the real runs. Never cite numbers from a LIMIT run.
LIMIT = None

DRIVE = Path("/content/drive/MyDrive/clinsam")
RAW, DATA, CACHE = DRIVE / "raw", DRIVE / "data", DRIVE / "cache"
WEIGHTS, CKPT = DRIVE / "weights", DRIVE / "checkpoints"
RES = DRIVE / ("results" if LIMIT is None else "results_smoke")
LOCAL = Path("/content/local")              # fast local disk for zips and unzipped raw data (wiped per session)
LOCAL_RAW = LOCAL / "raw"
REPO = Path("/content/ClinSAM-Loop")
for p in (RAW, DATA, CACHE, WEIGHTS, CKPT, RES, LOCAL_RAW):
    p.mkdir(parents=True, exist_ok=True)
L = f"--limit {LIMIT}" if LIMIT else ""
COMMON = f"--data-root {DATA} --cache-root {CACHE}"

def run(cmd: str, cwd: Path | None = None, check: bool = True) -> int:
    \"\"\"Run a shell command, stream its output, print the time it took, stop the notebook if it fails.\"\"\"
    print("$", cmd, flush=True)
    t0 = time.time()
    p = subprocess.Popen(["bash", "-c", cmd], cwd=cwd or (REPO if REPO.exists() else None),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         env={**os.environ, "PYTHONUNBUFFERED": "1"})  # show progress lines as they happen
    for line in p.stdout:
        print(line, end="", flush=True)
    p.wait()
    print(f"[took {(time.time() - t0) / 60:.1f} min]", flush=True)
    if check and p.returncode:
        raise RuntimeError(f"command failed (exit {p.returncode}): {cmd}")
    return p.returncode

def prepared(*folders) -> bool:
    \"\"\"True when every prepared dataset folder has its summary.json (prepare finished).\"\"\"
    return all((DATA / f / "summary.json").exists() for f in folders)

def size_ok(path: Path, min_bytes: int) -> bool:
    return path.exists() and path.stat().st_size >= min_bytes

total, used, free = shutil.disk_usage(DRIVE)
print(f"Drive: {free / 1e9:.1f} GB free of {total / 1e9:.1f} GB | results -> {RES}")
""")

code("""
# 3. Code + install (about 3 min). One pip command; SAM2_BUILD_CUDA=0 skips an optional CUDA extension.
if not REPO.exists():
    run(f"git clone -q https://github.com/utkarshmallik/ClinSAM-Loop.git {REPO}", cwd=Path("/content"))
else:
    run("git pull --ff-only")
os.chdir(REPO)
run("SAM2_BUILD_CUDA=0 pip install -q -r requirements-gpu.txt")
run('python -c "import sam2, segment_anything, codecarbon, gdown; print(\\'imports ok\\')"')
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
info = {"repo_commit": commit, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "limit": LIMIT}
(RES / f"run_info_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(info, indent=2))
print(info)
""")

md("""
## Part A: Kvasir-SEG and the AuxOL reproduction
""")

code("""
# 4. Kvasir-SEG (1,000 images, 46 MB). Open download from Simula.
# Colab's wget cannot verify datasets.simula.no's certificate chain, so we skip that check and verify the
# file size instead (46,227,172 bytes, the size the site reports). If the site is down, put kvasir-seg.zip
# in MyDrive/clinsam/raw/ by hand and run this cell again.
if prepared("kvasir"):
    print("Kvasir-SEG already prepared:", DATA / "kvasir")
else:
    z = RAW / "kvasir-seg.zip" if size_ok(RAW / "kvasir-seg.zip", 46_000_000) else LOCAL / "kvasir-seg.zip"
    if not size_ok(z, 46_000_000):
        run(f"wget -q --no-check-certificate https://datasets.simula.no/downloads/kvasir-seg.zip -O {z}")
    assert z.stat().st_size == 46_227_172, f"unexpected size {z.stat().st_size} bytes: download again"
    run(f"rm -rf {LOCAL_RAW}/kvasir-seg && mkdir -p {LOCAL_RAW}/kvasir-seg && unzip -q {z} -d {LOCAL_RAW}/kvasir-seg")
    run(f"python scripts/prepare_data.py --config configs/datasets/kvasir.yaml --raw-root {LOCAL_RAW} "
        f"--data-root {DATA} --summary-dir {RES}/data --overwrite")
""")

code("""
# 5. PraNet TestDataset (AuxOL's polyp test split: 62 + 380 + 196 + 100 + 60 = 798 images, 327 MB),
# from the Google Drive link in the PraNet README. Prepared twice: in our layout (pranet_test/) and in the
# layout the official AuxOL code reads (TestDatasets/Polyp/). If gdown fails ("too many users"), download
# TestDataset.zip from github.com/DengPingFan/PraNet by hand into MyDrive/clinsam/raw/ and run again.
PARTS = ["CVC-ClinicDB", "CVC-ColonDB", "ETIS-LaribPolypDB", "Kvasir", "CVC-300"]
if prepared(*[f"pranet_test/{p}" for p in PARTS]) and all((DATA / "TestDatasets/Polyp" / p).exists() for p in PARTS):
    print("PraNet TestDataset already prepared")
else:
    z = RAW / "TestDataset.zip" if size_ok(RAW / "TestDataset.zip", 300_000_000) else LOCAL / "TestDataset.zip"
    if not size_ok(z, 300_000_000):
        run(f"gdown 'https://drive.google.com/uc?id=1Y2z7FD5p5y31vkZwQQomXFRB0HutHyao' -O {z}")
    run(f"rm -rf {LOCAL_RAW}/pranet && mkdir -p {LOCAL_RAW}/pranet && unzip -q {z} -d {LOCAL_RAW}/pranet")
    if not (LOCAL_RAW / "pranet/TestDataset").exists():
        print(os.listdir(LOCAL_RAW / "pranet"))
        raise RuntimeError("expected a TestDataset/ folder inside the zip; see the listing above")
    run(f"python scripts/prepare_data.py --config configs/datasets/pranet_test.yaml --raw-root {LOCAL_RAW} "
        f"--data-root {DATA} --summary-dir {RES}/data --overwrite")
""")

code("""
# 6. SAM-H checkpoint (sam_vit_h_4b8939.pth, 2.4 GB) from Meta, kept on Drive. SAM 2.1-small comes from
# Hugging Face automatically in step 7.
ckpt_h = WEIGHTS / "sam_vit_h_4b8939.pth"
if size_ok(ckpt_h, 2_500_000_000):
    print(f"SAM-H checkpoint present: {ckpt_h.stat().st_size:,} bytes")
else:
    run(f"wget -q https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth -O {LOCAL}/sam_h.pth "
        f"&& cp {LOCAL}/sam_h.pth {ckpt_h}")
    print(f"downloaded: {ckpt_h.stat().st_size:,} bytes")
""")

code("""
# 7. SAM 2.1-small: cache box-prompt logits for Kvasir + the CVC-ClinicDB external test (resumes if cut off)
run(f"python scripts/cache_sam.py --experiment configs/experiments/sam2_baseline.yaml "
    f"--datasets kvasir pranet_test/CVC-ClinicDB {COMMON} {L} --results-dir {RES}/cache --emissions-dir {RES}")
""")

code("""
# 8. SAM 2 baseline (SAM alone): Dice, IoU, HD, HD95 per image, whole mask and cut to boxes
if LIMIT:
    print("skipped in a LIMIT run (the baseline scores whole datasets)")
else:
    run(f"python scripts/run_baseline.py --experiment configs/experiments/sam2_baseline.yaml "
        f"--datasets kvasir pranet_test/CVC-ClinicDB {COMMON} --out {RES}/baseline")
""")

code("""
# 9. ClinSAM-Loop online stream on Kvasir: 3 stream orders (seeds 0, 1, 2), each image scored before
# learning from it; then the U-Net is frozen and tested on CVC-ClinicDB. Finished orders are skipped on re-run.
run(f"python scripts/run_stream.py --experiment configs/experiments/clinsam_stream.yaml --streams kvasir "
    f"{COMMON} --ckpt-dir {CKPT} --results {RES} {L}")
""")

md("""
### AuxOL reproduction (Table I, SAM-H, box prompt)

Target, from the base paper's Table I, Kvasir row: SAM-H alone **90.34** Dice, SAM-H + AuxOL **93.00** Dice.
AuxOL ran **one continuous stream** over the 5 PraNet parts (CVC-ClinicDB → CVC-ColonDB → ETIS → Kvasir →
CVC-300), so 638 images come before Kvasir. Runs:

* **R1** the official code (github.com/qianxihaoyue/AuxOL), unchanged, as in its `run.sh`
* **R2** our implementation, same 5-part stream (`polyp5`)
* **R3** our implementation, Kvasir alone from a cold start (`kvasir_only`), a sensitivity check only

If these do not run before 9 Jan 2027, Epic 1 is reported as the SAM 2 baseline and the reproduction moves
to Sprint 2 (docs/reproduction_plan.md). Never report a reproduction that did not run.
""")

code("""
# 10. SAM-H cache on the 5 PraNet parts + SAM-H baseline (compare SAM-H alone with Table I)
run(f"python scripts/cache_sam.py --experiment configs/experiments/auxol_repro_samh.yaml "
    f"--weights-dir {WEIGHTS} {COMMON} {L} --results-dir {RES}/cache --emissions-dir {RES}")
if not LIMIT:
    run(f"python scripts/run_baseline.py --experiment configs/experiments/auxol_repro_samh.yaml "
        f"{COMMON} --out {RES}/baseline")
""")

code("""
# 11. R2 + R3: our AuxOL implementation on the SAM-H cache (official-code settings, seed 1234,
# deterministic). Writes results/stream/auxol_repro_samh/{polyp5,kvasir_only}/ including vs_table1.csv.
run(f"python scripts/run_stream.py --experiment configs/experiments/auxol_repro_samh.yaml --deterministic "
    f"{COMMON} --ckpt-dir {CKPT} --results {RES} {L}")
""")

code("""
# 12. R1: the official AuxOL code with run.sh's SAM settings. Its outputs (predicted masks and
# a figure per image) go to the local disk; only log.txt and the CSVs are copied to Drive.
# One compatibility patch, nothing else changed: metric.py calls np.reshape(x, newshape=...), a keyword
# that NumPy 2.x removed, so it is rewritten as np.reshape(x, ...) (same result). Recorded in patch.txt.
AUX = Path("/content/AuxOL")
OUT_LOCAL = LOCAL / "auxol_official"
OUT_DRIVE = RES / "repro" / "official_auxol"
if LIMIT:
    print("skipped in a LIMIT run")
elif list(OUT_DRIVE.glob("*/log.txt")) and list(OUT_DRIVE.glob("*/*dice*.csv")):
    print("R1 already done:", [p.parent.name for p in OUT_DRIVE.glob("*/log.txt")])
else:
    if not AUX.exists():
        run(f"git clone -q https://github.com/qianxihaoyue/AuxOL.git {AUX}", cwd=Path("/content"))
    aux_commit = subprocess.run(["git", "-C", str(AUX), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    run(f"sed -i 's/,newshape=/,/' {AUX}/metric.py && git -C {AUX} diff --stat")
    patch = subprocess.run(["git", "-C", str(AUX), "diff"], capture_output=True, text=True).stdout
    shutil.rmtree(OUT_LOCAL, ignore_errors=True)   # drop outputs of an earlier failed attempt
    run("pip install -q monai colorlog scikit-image tqdm")
    run(f"ln -sfn {DATA}/TestDatasets {AUX}/TestDatasets && mkdir -p {AUX}/checkpoints "
        f"&& ln -sf {WEIGHTS}/sam_vit_h_4b8939.pth {AUX}/checkpoints/sam_vit_h_4b8939.pth")
    run("CUBLAS_WORKSPACE_CONFIG=:4096:8 python main.py --directory Polyp "
        "--parts CVC-ClinicDB CVC-ColonDB ETIS-LaribPolypDB Kvasir CVC-300 --four_channel 1 --dice_percent 1 "
        "--interval 1 --model_name SAM --nums 32 --prompt bbox --bilinear --noise_type both --noise 0 "
        f"--prompt_noise 0 --prompt_noise_type lrud --result_path {OUT_LOCAL}", cwd=AUX)
    for d in OUT_LOCAL.iterdir():
        dst = OUT_DRIVE / d.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in list(d.glob("*.txt")) + list(d.glob("*.csv")):
            shutil.copy(f, dst / f.name)
        (dst / "auxol_commit.txt").write_text(aux_commit + "\\n")
        (dst / "patch.txt").write_text(patch)
    run(f"grep -h -i 'dice\\\\|hf' {OUT_DRIVE}/*/log.txt | tail -n 40", check=False)
""")

md("""
## Part B: ISIC 2018 (validation + test, 1,100 images)

New session? Run steps 1–3 first. The 10.4 GB ISIC training set is not used in Sprint 1.
""")

code("""
# 13. ISIC 2018 Task 1 validation + test, downloaded here from the official ISIC archive (CC-0). Nothing to
# upload: the four zips (2.4 GB) go to Colab's local disk, and only the prepared images + masks (2.6 GB) are
# written to Drive. With the SAM 2 cache (step 15, about 3-4.5 GB) and 3 U-Net checkpoints (0.2 GB),
# ISIC needs about 8 GB of free Drive space. This cell checks that before writing anything.
isic_cached = any(CACHE.glob("*/isic2018_valtest/meta.json"))
need_gb = (0 if prepared("isic2018_valtest") else 2.7) + (0 if isic_cached else 4.5) + 0.3
free_gb = shutil.disk_usage(DRIVE).free / 1e9
print(f"Drive: {free_gb:.1f} GB free, ISIC still needs about {need_gb:.1f} GB")
assert free_gb >= need_gb or LIMIT, (f"Free up Drive space first (need ~{need_gb:.1f} GB, have {free_gb:.1f} GB). "
                                     "Safe to delete: MyDrive/clinsam/raw/*.zip and the Trash (empty it).")
if prepared("isic2018_valtest"):
    print("ISIC 2018 val + test already prepared")
else:
    base = "https://isic-archive.s3.amazonaws.com/challenges/2018/"
    zips = {"ISIC2018_Task1-2_Validation_Input.zip": 239_231_159,       # 100 .jpg images
            "ISIC2018_Task1_Validation_GroundTruth.zip": 759_706,       # 100 *_segmentation.png masks
            "ISIC2018_Task1-2_Test_Input.zip": 2_370_457_338,           # 1,000 .jpg images
            "ISIC2018_Task1_Test_GroundTruth.zip": 9_680_101}           # 1,000 *_segmentation.png masks
    dst = LOCAL_RAW / "isic2018"
    run(f"rm -rf {dst} && mkdir -p {dst}")
    for z, nbytes in zips.items():
        if not size_ok(LOCAL / z, nbytes):
            run(f"wget -q -c {base}{z} -O {LOCAL}/{z}")
        assert size_ok(LOCAL / z, nbytes), f"{z}: incomplete download, run this cell again"
        run(f"unzip -q -o {LOCAL}/{z} -d {dst} && rm {LOCAL}/{z}")
    run(f"python scripts/prepare_data.py --config configs/datasets/isic2018_valtest.yaml --raw-root {LOCAL_RAW} "
        f"--data-root {DATA} --summary-dir {RES}/data --overwrite")
""")

code("""
# 14. OPTIONAL: PH2 from the UNOFFICIAL Kaggle mirror (spacesurfer/ph2-dataset; the official ADDI page is
# offline). Used as an external test for the ISIC stream only if prepared here. To use it: download the zip
# from Kaggle (needs an account) and put it at MyDrive/clinsam/raw/ph2.zip. Label any PH2 result as from
# the mirror. Without the zip this cell does nothing.
ph2_zip = RAW / "ph2.zip"
if prepared("ph2"):
    print("PH2 already prepared (unofficial mirror)")
elif ph2_zip.exists():
    run(f"rm -rf {LOCAL_RAW}/ph2 && mkdir -p {LOCAL_RAW}/ph2 && unzip -q {ph2_zip} -d {LOCAL_RAW}/ph2")
    run(f"python scripts/prepare_data.py --config configs/datasets/ph2.yaml --raw-root {LOCAL_RAW} "
        f"--data-root {DATA} --summary-dir {RES}/data --overwrite")
else:
    print("No MyDrive/clinsam/raw/ph2.zip: PH2 skipped (optional in Sprint 1)")
""")

code("""
# 15. SAM 2.1-small cache on ISIC (and PH2 if prepared)
ds_isic = "isic2018_valtest" + (" ph2" if prepared("ph2") else "")
run(f"python scripts/cache_sam.py --experiment configs/experiments/sam2_baseline.yaml --datasets {ds_isic} "
    f"{COMMON} {L} --results-dir {RES}/cache --emissions-dir {RES}")
run(f"du -sh {CACHE}/* {CACHE}/*/* 2>/dev/null | tail -n 12", check=False)
""")

code("""
# 16. SAM 2 baseline on every dataset (rewrites sam2_baseline_table.csv with all rows)
if LIMIT:
    print("skipped in a LIMIT run")
else:
    run(f"python scripts/run_baseline.py --experiment configs/experiments/sam2_baseline.yaml "
        f"--datasets kvasir pranet_test/CVC-ClinicDB {ds_isic} {COMMON} --out {RES}/baseline")
""")

code("""
# 17. ClinSAM-Loop stream on ISIC 2018 val + test, 3 orders (+ PH2 external test if prepared).
# ISIC images are large (median 7 MP, up to 31 MP). Progress prints every 100 images; a finished order is
# kept on Drive, so after a disconnect run steps 1-3 and this cell again and it carries on.
run(f"python scripts/run_stream.py --experiment configs/experiments/clinsam_stream.yaml --streams isic2018 "
    f"{COMMON} --ckpt-dir {CKPT} --results {RES} {L}")
""")

md("""
## Results
""")

code("""
# 18. Summary of what exists, then a zip of results/ to download. Unzip it into the repo's results/
# folder on the laptop and commit it: every number in our documents must come from these files.
import pandas as pd
for t in sorted(RES.glob("baseline/*_table.csv")):
    print("\\n==", t.relative_to(RES)); print(pd.read_csv(t).to_string(index=False))
for s in sorted(RES.glob("stream/*/*/summary.json")):
    j = json.loads(s.read_text()); a = j["across_seeds"]
    line = "  ".join(f"{k} {a[k]['mean']:.4f}±{a[k]['std']:.4f}" for k in ("sam_dice", "sambox_dice", "ours_dice",
                     "gain_vs_sambox_dice") if k in a)
    print(f"\\n== {s.parent.relative_to(RES)} ({len(j['seeds'])} seed(s)): {line}")
    for ext, v in j.get("external_across_seeds", {}).items():
        print(f"   external {ext}: " + "  ".join(f"{k} {v[k]['mean']:.4f}" for k in v))
for c in sorted(RES.glob("stream/*/*/vs_table1.csv")):
    print("\\n==", c.relative_to(RES)); print(pd.read_csv(c).to_string(index=False))
if (RES / "emissions.csv").exists():
    e = pd.read_csv(RES / "emissions.csv")
    print(f"\\n== CodeCarbon: {len(e)} runs, {e['energy_consumed'].sum():.4f} kWh, {e['emissions'].sum():.5f} kg CO2-eq")
zip_path = shutil.make_archive(f"/content/clinsam_{RES.name}", "zip", RES)
print("\\nzip:", zip_path, f"({Path(zip_path).stat().st_size / 1e6:.1f} MB)")
from google.colab import files
files.download(zip_path)
""")

code("""
# 19. Demo (Gradio): opens a public link. Uses the U-Net saved after the first Kvasir stream order.
# The cell keeps running while the demo is up: stop it with the stop button.
run("pip install -q gradio")
demo_ckpt = CKPT / "clinsam_sam2" / "kvasir" / "seed0.pt"
run(f"python app/demo.py --data-root {DATA} --dataset kvasir --results {RES} --share"
    + (f" --ckpt {demo_ckpt}" if demo_ckpt.exists() else ""), check=False)
""")


def build() -> dict:
    cells = []
    for kind, src in CELLS:
        lines = src.split("\n")
        source = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        cell = {"cell_type": kind, "metadata": {}, "source": source}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 0}


if __name__ == "__main__":
    out = Path(__file__).with_name("colab_run.ipynb")
    out.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out} ({len(CELLS)} cells)")
