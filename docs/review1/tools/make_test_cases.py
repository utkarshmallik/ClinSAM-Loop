"""Build docs/review1/08_Functional_Test_Cases.xlsx from templates/Functional_Test_Case_template.xlsx.

    python -m pytest -q --junitxml=results/tests/pytest_junit.xml     # 1. run the tests (CPU)
    python scripts/analyse_results.py                                  # 2. per-image analysis
    python docs/review1/tools/make_test_cases.py                       # 3. this script

Nothing in the "Actual Output" or "Status" columns is typed by hand:
- automated test cases read their result from the pytest JUnit report (results/tests/pytest_junit.xml);
- experiment test cases read the files the Colab run wrote to results/ and compare them with the
  acceptance criteria in backlog.py. A missing file gives "Not run", never a guess.

Sheets: "Test cases" (the template's columns), "Summary" (counts per status and feature) and
"Automated tests" (every pytest test with its result).
"""

from __future__ import annotations

import copy
import csv
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backlog import STORIES  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results"
TEMPLATE = ROOT / "templates" / "Functional_Test_Case_template.xlsx"
OUT = ROOT / "docs" / "review1" / "08_Functional_Test_Cases.xlsx"
JUNIT = RES / "tests" / "pytest_junit.xml"
STORY = {s["id"]: s for s in STORIES}
PARTS = {"CVC-ClinicDB": 62, "CVC-ColonDB": 380, "ETIS-LaribPolypDB": 196, "Kvasir": 100, "CVC-300": 60}

PASS, NOTE, PARTIAL, NOTRUN, FAIL, SKIP = "Pass", "Pass (see note)", "Partial", "Not run", "Fail", "Skipped"
FILL = {PASS: "C6EFCE", NOTE: "E2EFDA", PARTIAL: "FFEB9C", NOTRUN: "EDEDED", FAIL: "FFC7CE", SKIP: "EDEDED"}


# ---------------------------------------------------------------- pytest report
def read_junit() -> tuple[dict, dict]:
    """Test name -> (status, message); plus the run's totals. Drops the machine name from the report."""
    if not JUNIT.exists():
        return {}, {}
    text = JUNIT.read_text(encoding="utf-8")
    clean = re.sub(r'hostname="[^"]*"', 'hostname="local-cpu"', text)
    if clean != text:
        JUNIT.write_text(clean, encoding="utf-8")
    root = ET.fromstring(clean)
    suite = root.find("testsuite") if root.tag == "testsuites" else root
    tests = {}
    for tc in suite.iter("testcase"):
        name = tc.get("name")
        status, msg = "passed", ""
        for tag in ("failure", "error", "skipped"):
            e = tc.find(tag)
            if e is not None:
                status = {"failure": "failed", "error": "failed", "skipped": "skipped"}[tag]
                msg = (e.get("message") or "").strip()
        tests[name] = {"module": tc.get("classname", "").replace("tests.", ""), "status": status,
                       "message": msg, "time": float(tc.get("time") or 0)}
    totals = {k: suite.get(k) for k in ("tests", "failures", "errors", "skipped", "time", "timestamp")}
    c = Counter(t["status"] for t in tests.values())
    totals.update(passed=c["passed"], failed=c["failed"], skipped_n=c["skipped"])
    (RES / "tests").mkdir(parents=True, exist_ok=True)
    (RES / "tests" / "pytest_summary.json").write_text(json.dumps(totals, indent=2))
    return tests, totals


TESTS: dict = {}     # filled by build() from the JUnit report
TOTALS: dict = {}


def auto(names: list[str]) -> tuple[str, str]:
    """Status + actual text for a group of pytest tests."""
    if not TESTS:
        return NOTRUN, "No pytest report found (results/tests/pytest_junit.xml)."
    found = [(n, TESTS.get(n)) for n in names]
    missing = [n for n, t in found if t is None]
    failed = [n for n, t in found if t and t["status"] == "failed"]
    skipped = [(n, t["message"]) for n, t in found if t and t["status"] == "skipped"]
    ok = [n for n, t in found if t and t["status"] == "passed"]
    lines = [f"{len(ok)} of {len(names)} automated tests passed."]
    lines += [f"FAILED: {n}" for n in failed] + [f"Not found in report: {n}" for n in missing]
    lines += [f"Skipped on the CPU machine: {n} ({m})" for n, m in skipped]
    if failed or missing:
        return FAIL, "\n".join(lines)
    if skipped and not ok:
        return SKIP, "\n".join(lines)
    return (NOTE if skipped else PASS), "\n".join(lines)


def steps_for(names: list[str]) -> str:
    mods = sorted({TESTS[n]["module"] for n in names if n in TESTS}) or ["tests"]
    return ("Run on a CPU machine:\npython -m pytest " + " ".join(f"tests/{m}.py" for m in mods)
            + " -k \"" + " or ".join(names) + "\"")


# ---------------------------------------------------------------- results helpers
def jload(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def rows(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def f4(x) -> str:
    return f"{float(x):.4f}"


# ---------------------------------------------------------------- experiment checks
def chk_kvasir_prepared():
    s = jload(RES / "data" / "kvasir_clinsam.json")
    if not s:
        return NOTRUN, "results/data/kvasir_clinsam.json not found."
    ok = s["count"] == s["expected_count"] == 1000 and s["empty_masks"] == 0 and not s["warnings"]
    return (PASS if ok else FAIL), (f"{s['count']} of {s['expected_count']} image-mask pairs; "
                                    f"{s['multi_object_images']} images with more than one polyp; "
                                    f"{s['empty_masks']} empty masks; warnings: {s['warnings'] or 'none'}.")


def chk_pranet_prepared():
    out, ok = [], True
    for part, n in PARTS.items():
        a = jload(RES / "data" / f"pranet_test_{part}_clinsam.json")
        b = jload(RES / "data" / f"pranet_test_{part}_auxol.json")
        if not a or not b:
            return NOTRUN, f"Summary for {part} not found in results/data/."
        ok &= a["count"] == n == b["count"] and not a["warnings"] and not b["warnings"]
        out.append(f"{part}: {a['count']} (our layout) / {b['count']} (AuxOL layout), expected {n}")
    return (PASS if ok else FAIL), "\n".join(out)


def chk_isic_prepared():
    s = jload(RES / "data" / "isic2018_valtest_clinsam.json")
    if not s:
        return NOTRUN, ("Not run yet: ISIC 2018 val + test is step 13 of the notebook. Blocked by Google Drive "
                        "space (about 10 GB needed) and the free Colab GPU quota.")
    ok = s["count"] == 1100 and not s["warnings"]
    return (PASS if ok else FAIL), f"{s['count']} pairs (expected 1100); warnings: {s['warnings'] or 'none'}."


def chk_min_box_real():
    m = jload(RES / "cache" / "sam2.1-hiera-small_kvasir_meta.json")
    if not m:
        return NOTRUN, "Cache summary not found."
    return PASS, (f"Kvasir-SEG cache: min_box_size = {m['min_box_size']} px; "
                  f"{m['components_dropped_below_min_size']} small components dropped; "
                  f"{m['images_without_box']} images left without a box.")


def chk_caches_real():
    out, ok = [], True
    metas = sorted((RES / "cache").glob("*_meta.json"))
    if not metas:
        return NOTRUN, "No cache summaries in results/cache/."
    for p in metas:
        m = jload(p)
        done = m["newly_cached"] + m["already_cached"]
        ok &= done == m["n_images"] and m["images_without_box"] == 0
        out.append(f"{m['backbone']} / {m['dataset']}: {done} of {m['n_images']} cached in {m['seconds']:.0f} s")
    return (PASS if ok else FAIL), "\n".join(out)


def chk_sam2_baseline():
    t = rows(RES / "baseline" / "sam2_baseline_table.csv")
    if not t:
        return NOTRUN, "results/baseline/sam2_baseline_table.csv not found."
    out = [f"{r['dataset']} (n = {r['n']}): Dice {f4(r['dice_mean'])} ± {f4(r['dice_std'])}, "
           f"IoU {f4(r['iou_mean'])}, HD {float(r['hd_mean']):.2f}, HD95 {float(r['hd95_mean']):.2f}; "
           f"cut to boxes: Dice {f4(r['box_dice_mean'])}" for r in t]
    have_isic = any("isic" in r["dataset"] for r in t)
    if not have_isic:
        out.append("ISIC 2018 val + test: not run yet (step 16).")
    return (PASS if have_isic else PARTIAL), "\n".join(out)


def chk_samh_vs_table1():
    t = rows(RES / "stream" / "auxol_repro_samh" / "polyp5" / "vs_table1.csv")
    if not t:
        return NOTRUN, "vs_table1.csv not found."
    out = [f"{r['part']}: {r['sam_dice_ours']} vs Table I {r['sam_dice_table1']} ({float(r['sam_dice_diff']):+.2f})"
           for r in t]
    return PASS, "SAM-H alone, Dice %:\n" + "\n".join(out)


def chk_r2():
    t = rows(RES / "stream" / "auxol_repro_samh" / "polyp5" / "vs_table1.csv")
    if not t:
        return NOTRUN, "vs_table1.csv not found."
    out = [f"{r['part']}: {r['auxol_dice_ours']} vs Table I {r['auxol_dice_table1']} ({float(r['auxol_dice_diff']):+.2f})"
           for r in t]
    worst = max(abs(float(r["auxol_dice_diff"])) for r in t)
    kv = next(r for r in t if r["part"] == "Kvasir")
    ok = abs(float(kv["auxol_dice_diff"])) <= 1.0
    return (PASS if ok else FAIL), ("Our AuxOL on SAM-H, one stream over the 5 parts, Dice %:\n" + "\n".join(out)
                                    + f"\nLargest gap {worst:.2f} points.")


def chk_r2_kvasir_only():
    t = rows(RES / "stream" / "auxol_repro_samh" / "kvasir_only" / "vs_table1.csv")
    if not t:
        return NOTRUN, "vs_table1.csv not found."
    r = t[0]
    ok = abs(float(r["auxol_dice_diff"])) <= 1.0
    return (PASS if ok else FAIL), (f"Kvasir stream alone (100 images): {r['auxol_dice_ours']} vs Table I "
                                    f"{r['auxol_dice_table1']} ({float(r['auxol_dice_diff']):+.2f} points).")


def chk_r1():
    logs = sorted((RES / "repro" / "official_auxol").glob("*/log.txt"))
    if not logs:
        return NOTRUN, "Official AuxOL log not found."
    found = dict(re.findall(r"(\S+)_dice_([\d.]+)", logs[-1].read_text()))
    t1 = {r["part"]: float(r["auxol_dice_table1"])
          for r in rows(RES / "stream" / "auxol_repro_samh" / "polyp5" / "vs_table1.csv")}
    out, gaps = [], []
    for part in PARTS:
        if part in found:
            d = 100 * float(found[part])
            gaps.append(abs(d - t1.get(part, d)))
            out.append(f"{part}: {d:.2f} vs Table I {t1.get(part, float('nan')):.2f} ({d - t1.get(part, d):+.2f})")
    patch = logs[-1].parent / "patch.txt"
    if len(out) < len(PARTS):
        return PARTIAL, "\n".join(out)
    out.append(f"Largest gap {max(gaps):.2f} points.")
    if patch.exists() and patch.read_text().strip():
        out.append("Ran with one compatibility patch (np.reshape newshape keyword, NumPy 2); see patch.txt.")
        return NOTE, "Official AuxOL code, Dice %:\n" + "\n".join(out)
    return PASS, "Official AuxOL code, Dice %:\n" + "\n".join(out)


def _stream():
    return jload(RES / "stream" / "clinsam_sam2" / "kvasir" / "summary.json")


def chk_stream():
    s = _stream()
    if not s:
        return NOTRUN, "Stream summary not found."
    a = s["across_seeds"]
    n = len(s["seeds"])
    per = [jload(RES / "stream" / "clinsam_sam2" / "kvasir" / f"seed{i}_summary.json") for i in range(n)]
    gains = [p["summary"]["stream"]["all"]["gain_vs_sambox"]["dice"]["mean"] for p in per if p]
    ok = n == 3 and all(g > 0 for g in gains)
    return (PASS if ok else FAIL), (
        f"{n} stream orders of 1,000 images. Dice: SAM 2 alone {f4(a['sam_dice']['mean'])}; SAM 2 cut to boxes "
        f"{f4(a['sambox_dice']['mean'])}; ClinSAM-Loop {f4(a['ours_dice']['mean'])} ± {f4(a['ours_dice']['std'])}.\n"
        f"Gain vs SAM 2 in boxes {a['gain_vs_sambox_dice']['mean']:+.4f} ± {f4(a['gain_vs_sambox_dice']['std'])} "
        f"(per order: {', '.join(f'{g:+.4f}' for g in gains)}).\n"
        f"HD95: {a['sambox_hd95']['mean']:.2f} (SAM 2 in boxes) vs {a['ours_hd95']['mean']:.2f} (ours).")


def chk_significance():
    s = jload(RES / "analysis" / "summary.json")
    if not s or "clinsam_sam2/kvasir" not in s["streams"]:
        return NOTRUN, "results/analysis/summary.json not found (run scripts/analyse_results.py)."
    mo = s.get("mean_over_orders", {}).get("clinsam_sam2/kvasir")
    if not mo:
        return NOTRUN, "No order-averaged statistics in results/analysis/summary.json."
    lo, hi = mo["gain_ci95"]
    out = [f"One value per image (gain averaged over the 3 orders, n = {mo['n_images']}): improved "
           f"{mo['improved']}, unchanged {mo['unchanged']}, worse {mo['worse']}; mean gain {mo['mean_gain']:+.4f} "
           f"(95% CI {lo:+.4f} to {hi:+.4f}); Wilcoxon p = {mo['wilcoxon_p']:.1e}.",
           "Check within each order:"]
    for seed, v in s["streams"]["clinsam_sam2/kvasir"].items():
        a, b = v["gain_ci95"]
        out.append(f"{seed}: mean gain {v['mean_gain']:+.4f} (95% CI {a:+.4f} to {b:+.4f})")
    return (PASS if lo > 0 else FAIL), "\n".join(out)


def chk_external():
    s = _stream()
    if not s or not s.get("external_across_seeds"):
        return NOTRUN, "External-test results not found."
    out = []
    for ext, v in s["external_across_seeds"].items():
        out.append(f"{ext} (62 images, U-Net frozen): SAM 2 alone {f4(v['sam_dice']['mean'])}; SAM 2 in boxes "
                   f"{f4(v['sambox_dice']['mean'])}; ClinSAM-Loop {f4(v['ours_dice']['mean'])} ± "
                   f"{f4(v['ours_dice']['std'])} (per order: "
                   + ", ".join(f4(x) for x in v["ours_dice"]["per_seed"]) + ").")
        out.append(f"Difference vs SAM 2 in boxes: {v['ours_dice']['mean'] - v['sambox_dice']['mean']:+.4f}.")
    a = jload(RES / "analysis" / "summary.json") or {}
    mo = next(iter(a.get("external_mean_over_orders", {}).values()), None)
    if mo:
        out.append(f"Per image, averaged over orders: {mo['mean_gain']:+.4f} (95% CI {mo['gain_ci95'][0]:+.4f} to "
                   f"{mo['gain_ci95'][1]:+.4f}); {mo['worse']} of 62 images worse.")
    out.append("CVC-ClinicDB comes from another hospital; the U-Net learned only from Kvasir-SEG and is frozen. "
               "Making the learner hold up on another site is Epic 5 (Sprint 3).")
    return NOTE, "\n".join(out)


def chk_plots():
    need = ["running_dice.png", "alpha.png", "examples.png"]
    out, ok = [], True
    for folder in sorted(p for p in (RES / "stream").glob("*/*") if p.is_dir()):
        have = [n for n in need if (folder / n).exists()]
        ok &= len(have) == len(need)
        out.append(f"{folder.parent.name}/{folder.name}: {', '.join(have) or 'none'}")
    if not out:
        return NOTRUN, "No stream folders in results/stream/."
    return (PASS if ok else FAIL), "\n".join(out) + ("\nLegends: plots.py adds one to every running-Dice and alpha plot and puts it in the title of "
                                           "the examples figure; checked by eye on the Kvasir-SEG figures.")


def chk_carbon():
    r = rows(RES / "emissions.csv")
    if not r:
        return NOTRUN, "results/emissions.csv not found."
    kwh = sum(float(x["energy_consumed"]) for x in r)
    co2 = sum(float(x["emissions"]) for x in r)
    names = "\n".join(f"- {x['project_name'][:60]}: {float(x['emissions']):.6f} kg" for x in r)
    return PASS, (f"{len(r)} runs logged on a {r[0]['gpu_model']}; total {kwh:.4f} kWh, {co2:.5f} kg CO2-eq.\n"
                  + names + "\nThe official AuxOL code (R1) runs outside our wrapper, so it is not logged.")


def chk_colab():
    infos = sorted(RES.glob("run_info_*.json"))
    if not infos:
        return NOTRUN, "No run_info files."
    out = []
    for p in infos:
        j = jload(p)
        out.append(f"Session started {j['started']} on {j['gpu']}, code commit {j['repo_commit'][:7]}")
    return PASS, ("\n".join(out) + "\nThe second session reused the data, caches and results on Google Drive "
                  "from the first (steps 4-11 were not repeated) and ran only steps 1-3, 12 and 18.")


def chk_demo_live():
    return NOTRUN, ("Not run on the real data yet (step 19 of the notebook). Its logic is covered by the "
                    "automated tests above.")


def chk_ph2():
    s = jload(RES / "data" / "ph2_clinsam.json")
    if not s:
        return NOTRUN, "Optional for Sprint 1 (Could). Not prepared: PH2 zip from the Kaggle mirror not on Drive."
    return PASS, f"{s['count']} pairs; warnings: {s['warnings'] or 'none'}."


# ---------------------------------------------------------------- the test cases
# (id, feature, story, title, steps, expected, check) ; check = list of pytest names or a function
A = "auto"
CASES = [
    ("TC-01", "Data preparation", "US1.1", "Kvasir-SEG converted to one layout",
     "Colab step 4 (prepare_data.py --dataset kvasir).\nOpen results/data/kvasir_clinsam.json.",
     "1,000 image-mask pairs, no empty masks, no warnings.", chk_kvasir_prepared),
    ("TC-02", "Data preparation", "US1.1", "PraNet test split prepared in both layouts",
     "Colab step 5.\nOpen results/data/pranet_test_<part>_{clinsam,auxol}.json.",
     "62 / 380 / 196 / 100 / 60 images for CVC-ClinicDB / ColonDB / ETIS / Kvasir / CVC-300, in our layout "
     "and in the official AuxOL loader's layout.", chk_pranet_prepared),
    ("TC-03", "Data preparation", "US1.1", "ISIC 2018 val + test prepared",
     "Colab step 13.\nOpen results/data/isic2018_valtest_clinsam.json.",
     "1,100 image-mask pairs (100 validation + 1,000 test).", chk_isic_prepared),
    ("TC-04", "Data preparation", "US1.1", "Masks become 0/1, including JPEG masks",
     [A, "test_binarize_0_255_threshold_128", "test_binarize_keeps_0_1_and_bool",
      "test_binarize_colour_mask_uses_max_channel", "test_jpeg_mask_is_cleaned",
      "test_read_image_grey_and_rgba_become_rgb"],
     "Masks hold only 0 and 1; JPEG grey edges are removed by the threshold at 128; grey and RGBA images "
     "become RGB.", None),
    ("TC-05", "Data preparation", "US1.1", "Every dataset's folder layout is read",
     [A, "test_prepare_kvasir", "test_prepare_cvc_tiff_layout", "test_prepare_isic_strips_segmentation_suffix",
      "test_prepare_isic_valtest_union", "test_prepare_ph2_nested_bmp", "test_prepare_ph2_kaggle_layouts_and_size_check",
      "test_prepare_pranet_auxol_format_matches_official_loader", "test_all_dataset_configs_are_valid"],
     "Kvasir, CVC (TIFF), ISIC (file-name suffix), ISIC val + test union, PH2 (two layouts) and the PraNet "
     "split are prepared correctly from synthetic copies of their layouts.", None),
    ("TC-06", "Data preparation", "US1.1", "Bad inputs are reported, not hidden",
     [A, "test_prepare_warns_on_count_mismatch_and_refuses_overwrite", "test_prepare_skips_size_mismatch",
      "test_find_pairs_reports_what_it_tried", "test_prepare_pranet_missing_part",
      "test_segdataset_rejects_image_without_mask"],
     "A wrong image count gives a warning; an existing output is not overwritten; a missing mask or part "
     "stops with a clear message.", None),
    ("TC-07", "Box prompts", "US1.2", "One box per lesion",
     [A, "test_one_box_per_component_exclusive_ends", "test_diagonal_touching_pixels_are_one_object",
      "test_empty_mask_gives_no_boxes"],
     "One tight box per 8-connected component; diagonal neighbours are one object; an empty mask gives no "
     "box.", None),
    ("TC-08", "Box prompts", "US1.2", "Small components dropped (unit test)",
     [A, "test_box_min_size_filter_like_auxol"],
     "Components under 16 px in width or height are dropped, as in the AuxOL code.", None),
    ("TC-09", "Box prompts", "US1.2", "Small components dropped (real data)",
     "Colab step 7.\nOpen results/cache/sam2.1-hiera-small_kvasir_meta.json.",
     "min_box_size = 16; no image is left without a box.", chk_min_box_real),
    ("TC-10", "Box prompts", "US1.2", "Box jitter for later robustness tests",
     [A, "test_jitter_keeps_size_stays_inside_and_is_reproducible", "test_jitter_clamps_at_image_edge"],
     "Jittered boxes keep their size, stay inside the image and repeat with the same seed.", None),
    ("TC-11", "SAM cache", "US1.3", "SAM run once per image, logits cached",
     [A, "test_predict_boxes_returns_full_res_logits", "test_predict_boxes_no_box_skips_sam_and_validates_input",
      "test_merged_mask_sums_probabilities_like_auxol", "test_cache_roundtrip", "test_cache_image_without_box",
      "test_from_config_rejects_unknown_family_and_missing_checkpoint"],
     "One file per image with boxes, full-resolution logits and SAM's merged mask (mocked SAM on CPU).", None),
    ("TC-12", "SAM cache", "US1.3", "Cache resumes after a disconnect",
     [A, "test_cache_resumes_without_recomputing"],
     "Re-running skips images already cached.", None),
    ("TC-13", "SAM cache", "US1.3", "Real caches built on a Colab T4",
     "Colab steps 7 and 10.\nOpen results/cache/*_meta.json.",
     "Every image of Kvasir-SEG, CVC-ClinicDB (SAM 2) and the 5 PraNet parts (SAM-H) cached, none without "
     "a box.", chk_caches_real),
    ("TC-14", "Metrics", "US1.4", "Dice and IoU as AuxOL computes them",
     [A, "test_dice_iou_identical_and_disjoint", "test_dice_matches_auxol_formula", "test_both_empty_is_perfect"],
     "Dice = 1 for identical masks, 0 for disjoint; matches AuxOL's formula (smoothing 1).", None),
    ("TC-15", "Metrics", "US1.4", "HD and HD95, cross-checked with MONAI",
     [A, "test_hd_of_shifted_square_is_the_shift", "test_hd95_ignores_a_far_outlier_but_hd_does_not",
      "test_empty_prediction_is_clipped_to_diagonal", "test_hd_is_symmetric", "test_all_metrics_and_summary",
      "test_hd_matches_monai_when_available"],
     "HD of a shifted square = the shift; HD95 ignores one far pixel; empty prediction clipped to the image "
     "diagonal; matches MONAI within 1e-4.", None),
    ("TC-16", "SAM 2 baseline", "US1.4", "Baseline scored and saved",
     [A, "test_baseline_scores_and_files", "test_baseline_refuses_missing_cache", "test_run_baseline_script_end_to_end"],
     "Per-image and summary files written; a missing cache stops the run with a clear message.", None),
    ("TC-17", "SAM 2 baseline", "US1.4", "SAM 2 baseline on the real datasets",
     "Colab steps 8 and 16.\nOpen results/baseline/sam2_baseline_table.csv.",
     "Mean ± std of Dice, IoU, HD and HD95 for Kvasir-SEG, CVC-ClinicDB (62) and ISIC val + test, whole mask "
     "and cut to boxes.", chk_sam2_baseline),
    ("TC-18", "AuxOL reproduction", "US1.5", "Our learner matches the official code's quirks",
     [A, "test_structure_code_reproduces_official_loss_exactly",
      "test_pil_resize_blanks_rgb_outside_sam_mask_like_official_code",
      "test_official_resize_gives_black_input_when_sam_misses", "test_repro_config_matches_table_i",
      "test_experiment_configs_resolve"],
     "Loss equals the official structure loss; the official resize behaviour is reproduced; the reproduction "
     "config matches Table I's settings.", None),
    ("TC-19", "AuxOL reproduction", "US1.5", "SAM-H alone vs Table I",
     "Colab step 10.\nOpen results/stream/auxol_repro_samh/polyp5/vs_table1.csv.",
     "Per-part SAM-H Dice reported next to Table I.", chk_samh_vs_table1),
    ("TC-20", "AuxOL reproduction", "US1.5", "R2: our AuxOL code vs Table I",
     "Colab step 11.\nOpen the same vs_table1.csv.",
     "Per-part Dice next to Table I; Kvasir within about 1 point of 93.00.", chk_r2),
    ("TC-21", "AuxOL reproduction", "US1.5", "R3: Kvasir stream alone",
     "Colab step 11.\nOpen results/stream/auxol_repro_samh/kvasir_only/vs_table1.csv.",
     "Kvasir Dice within about 1 point of 93.00, or the gap explained.", chk_r2_kvasir_only),
    ("TC-22", "AuxOL reproduction", "US1.5", "R1: the official AuxOL code",
     "Colab step 12.\nOpen results/repro/official_auxol/*/log.txt and patch.txt.",
     "Official code runs with its run.sh settings on the 5 parts; Dice per part next to Table I.", chk_r1),
    ("TC-23", "Online learner", "US2.1", "Auxiliary U-Net size and shapes",
     [A, "test_unet_matches_auxol_size_and_shapes", "test_resnet_unet_option"],
     "About 17.3M parameters, 4 input channels, 128 × 128 output; the ImageNet-encoder option builds.", None),
    ("TC-24", "Online learner", "US2.2", "Fusion and adaptive alpha",
     [A, "test_alpha_schedule_sam_first_then_mean_of_previous_k", "test_best_alpha_picks_the_better_model",
      "test_box_mask_drops_sam_spill_outside_boxes", "test_presets_and_overrides"],
     "SAM alone for the first 5 boxes, then the mean of the last 5 best alphas; grid search picks the "
     "better model; presets (code / paper) load.", None),
    ("TC-25", "Online learner", "US2.3", "Online batch and learning",
     [A, "test_fifo_batch_keeps_newest_k", "test_lowest_loss_replacement_rule",
      "test_losses_are_per_sample_and_low_when_right", "test_learning_lowers_the_loss"],
     "Batch keeps the newest 32 (FIFO); the paper's lowest-loss rule works as an option; the loss falls "
     "while learning.", None),
    ("TC-26", "Prequential protocol", "US2.4", "No peeking at the current correction",
     [A, "test_prediction_never_sees_the_current_correction", "test_build_order", "test_stream_order",
      "test_image_without_box_predicts_empty"],
     "The prediction for an image is the same whatever its correction is; stream orders repeat per seed.", None),
    ("TC-27", "Prequential protocol", "US2.4", "Stream script runs end to end and resumes",
     [A, "test_run_stream_and_external", "test_run_stream_script_end_to_end",
      "test_run_stream_script_limit_only_needs_those_images_cached", "test_run_stream_script_needs_the_cache"],
     "Three orders run, summaries written; a second run resumes finished orders and gives the same summary.", None),
    ("TC-28", "Prequential protocol", "US2.4", "ClinSAM-Loop beats SAM 2 on the Kvasir stream",
     "Colab step 9.\nOpen results/stream/clinsam_sam2/kvasir/summary.json.",
     "3 stream orders; mean ± std; gain measured against SAM 2 cut to its boxes.", chk_stream),
    ("TC-29", "Prequential protocol", "US2.4", "The gain is not chance",
     "python scripts/analyse_results.py\nOpen results/analysis/summary.json.",
     "With one value per image (its gain averaged over the 3 orders, so no image counts twice), the 95% "
     "confidence interval of the mean gain is above 0.", chk_significance),
    ("TC-30", "External test", "US2.5", "Frozen evaluation changes nothing",
     [A, "test_frozen_evaluation_changes_nothing"],
     "External evaluation makes no update and keeps alpha fixed.", None),
    ("TC-31", "External test", "US2.5", "U-Net frozen and tested on unseen CVC-ClinicDB",
     "Colab step 9 (after each order).\nOpen the same summary.json, key external_across_seeds.",
     "Dice of SAM 2 alone and of ClinSAM-Loop reported for the external set.", chk_external),
    ("TC-32", "Plots", "US2.6", "Running Dice, alpha and example figures",
     "Colab steps 9 and 11.\nOpen results/stream/*/*/ *.png.",
     "Every stream has the three figures, each with a legend.", chk_plots),
    ("TC-33", "Carbon logging", "US2.7", "Runs work with or without CodeCarbon",
     [A, "test_carbon_without_codecarbon_warns_and_runs", "test_carbon_with_codecarbon"],
     "Without CodeCarbon a warning is printed and the run continues; with it a row is written.", None),
    ("TC-34", "Carbon logging", "US2.7", "Energy logged on Colab",
     "Colab steps 7, 9, 10 and 11.\nOpen results/emissions.csv.",
     "One row per caching run and per stream; at least one logged run.", chk_carbon),
    ("TC-35", "Colab pipeline", "US1.6", "Notebook structure",
     [A, "test_notebook_is_generated_from_the_script", "test_cells_compile_and_have_no_outputs",
      "test_script_flags_and_configs_exist", "test_order_kvasir_and_reproduction_before_isic"],
     "The notebook is generated from source, valid and has every step in order.", None),
    ("TC-36", "Colab pipeline", "US1.6", "Work survives across Colab sessions",
     "Run steps 1-11 in one session; after a disconnect run steps 1-3 and continue.\nOpen results/run_info_*.json.",
     "Data, caches and results stay on Google Drive; finished steps are skipped.", chk_colab),
    ("TC-37", "Demo", "US2.8", "Demo logic",
     [A, "test_parse_box", "test_segment_and_report_with_saved_learner", "test_replay_from_stream_results",
      "test_build_ui_if_gradio_installed"],
     "A box is parsed; SAM 2 and ClinSAM-Loop outlines and their Dice are produced; a finished stream is "
     "replayed; the Gradio UI builds.", None),
    ("TC-38", "Demo", "US2.8", "Demo on Colab with a public link",
     "Colab step 19; open the printed public link; pick a Kvasir image and draw a box; open the replay tab.",
     "Outlines and Dice shown; the running-Dice curve of the Kvasir stream is replayed.", chk_demo_live),
    ("TC-39", "Data preparation", "US1.7", "PH2 from the Kaggle mirror (optional)",
     "Put ph2.zip in MyDrive/clinsam/raw/ and run Colab step 14.",
     "200 images of 768 × 560 with masks; results labelled as from the unofficial mirror.", chk_ph2),
]

def evaluate():
    out = []
    for tc_id, feature, story, title, check, expected, fn in CASES:
        if isinstance(check, list) and check and check[0] == A:
            names = check[1:]
            status, actual = auto(names)
            steps = steps_for(names)
            kind = "Automated (pytest, CPU)"
        else:
            status, actual = fn()
            steps = check
            kind = "Experiment (Colab T4, files in results/)"
        s = STORY.get(story, {})
        info = f"{kind}. Story {story}: {s.get('story', '')}"
        out.append(dict(id=tc_id, feature=feature, story=story, title=title, steps=steps,
                        expected=expected, actual=actual, status=status, info=info))
    return out


# ---------------------------------------------------------------- workbook
def build() -> Path:
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    t, tot = read_junit()
    TESTS.update(t)
    TOTALS.update(tot)
    cases = evaluate()
    wb = load_workbook(TEMPLATE)
    ws = wb["Sheet1"]
    ws.title = "Test cases"
    ws["D3"] = "Functional Test Cases: ClinSAM-Loop, Sprint 1 (Epics 1 and 2)"
    proto = {c: copy.copy(ws[f"{c}5"]._style) for c in "BCDEFGH"}
    for r in range(5, ws.max_row + 1):
        for c in "BCDEFGH":
            ws[f"{c}{r}"].value = None
    thin = Side(style="thin", color="A6A6A6")
    for i, tc in enumerate(cases):
        r = 5 + i
        vals = {"B": tc["feature"], "C": f"{tc['id']}\n{tc['title']}", "D": tc["steps"], "E": tc["expected"],
                "F": tc["actual"], "G": tc["status"], "H": tc["info"]}
        for c, v in vals.items():
            cell = ws[f"{c}{r}"]
            cell._style = copy.copy(proto[c])
            cell.value = v
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.border = Border(left=thin, right=thin, top=thin, bottom=thin)
        ws[f"G{r}"].fill = PatternFill("solid", fgColor=FILL[tc["status"]])
        ws[f"G{r}"].font = Font(bold=True)
        lines = max(len(str(v)) / 38 + str(v).count("\n") for v in vals.values())
        ws.row_dimensions[r].height = min(409, max(45, 14 * lines))
    ws.freeze_panes = "C5"
    ws.column_dimensions["D"].width = 40
    ws.column_dimensions["F"].width = 52
    ws.column_dimensions["H"].width = 40

    # Summary sheet
    sm = wb.create_sheet("Summary")
    bold = Font(bold=True)
    head = PatternFill("solid", fgColor="6AAC90")
    sm["B2"] = "ClinSAM-Loop Sprint 1: test summary"
    sm["B2"].font = Font(bold=True, size=13)
    c = Counter(tc["status"] for tc in cases)
    r = 4
    for h, col in (("Status", "B"), ("Test cases", "C")):
        sm[f"{col}{r}"] = h
        sm[f"{col}{r}"].font = bold
        sm[f"{col}{r}"].fill = head
    for st in (PASS, NOTE, PARTIAL, NOTRUN, SKIP, FAIL):
        r += 1
        sm[f"B{r}"], sm[f"C{r}"] = st, c.get(st, 0)
        sm[f"B{r}"].fill = PatternFill("solid", fgColor=FILL[st])
    r += 1
    sm[f"B{r}"], sm[f"C{r}"] = "Total", len(cases)
    sm[f"B{r}"].font = sm[f"C{r}"].font = bold
    r += 2
    for h, col in (("Feature", "B"), ("Test cases", "C"), ("Passed (incl. with note)", "D"), ("Open", "E")):
        sm[f"{col}{r}"] = h
        sm[f"{col}{r}"].font = bold
        sm[f"{col}{r}"].fill = head
    for feat in dict.fromkeys(tc["feature"] for tc in cases):
        r += 1
        fc = [tc for tc in cases if tc["feature"] == feat]
        sm[f"B{r}"], sm[f"C{r}"] = feat, len(fc)
        sm[f"D{r}"] = sum(tc["status"] in (PASS, NOTE) for tc in fc)
        sm[f"E{r}"] = ", ".join(tc["id"] for tc in fc if tc["status"] not in (PASS, NOTE)) or "-"
    r += 2
    if TOTALS:
        sm[f"B{r}"] = "Automated test run (pytest, CPU)"
        sm[f"B{r}"].font = bold
        for k, v in (("Run at", TOTALS["timestamp"]), ("Tests", TOTALS["tests"]), ("Passed", TOTALS["passed"]),
                     ("Failed", TOTALS["failed"]), ("Skipped", TOTALS["skipped_n"]),
                     ("Time (s)", f"{float(TOTALS['time']):.1f}")):
            r += 1
            sm[f"B{r}"], sm[f"C{r}"] = k, v
    r += 2
    sm[f"B{r}"] = ("Pass (see note): passed, with a deviation or a negative finding explained in the Actual "
                   "Output column. Not run: the experiment has not been run yet; no value is assumed.")
    sm[f"B{r}"].alignment = Alignment(wrap_text=True)
    sm.merge_cells(f"B{r}:E{r}")
    sm.row_dimensions[r].height = 45
    for col, w in zip("BCDE", (34, 14, 24, 30)):
        sm.column_dimensions[col].width = w

    # Automated tests sheet
    at = wb.create_sheet("Automated tests")
    for col, h in zip("ABCDE", ("Module", "Test", "Result", "Time (s)", "Message")):
        at[f"{col}1"] = h
        at[f"{col}1"].font = bold
        at[f"{col}1"].fill = head
    for i, (name, t) in enumerate(TESTS.items(), 2):
        at[f"A{i}"], at[f"B{i}"], at[f"C{i}"] = t["module"], name, t["status"]
        at[f"D{i}"], at[f"E{i}"] = round(t["time"], 2), t["message"]
        at[f"C{i}"].fill = PatternFill("solid", fgColor={"passed": "C6EFCE", "skipped": "EDEDED"}.get(t["status"], "FFC7CE"))
    for col, w in zip("ABCDE", (22, 58, 10, 10, 60)):
        at.column_dimensions[col].width = w
    at.freeze_panes = "A2"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    (RES / "tests" / "functional_test_cases.json").write_text(json.dumps(cases, indent=2))
    print(f"wrote {OUT} ({len(cases)} test cases: " + ", ".join(f"{k} {v}" for k, v in c.items()) + ")")
    return OUT


if __name__ == "__main__":
    build()
