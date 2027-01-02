"""Run the online learner over each stream of an experiment, for each seed, then the external tests.

    python scripts/run_stream.py --experiment configs/experiments/clinsam_stream.yaml \
        --data-root /content/drive/MyDrive/clinsam/data --cache-root /content/drive/MyDrive/clinsam/cache \
        --ckpt-dir /content/drive/MyDrive/clinsam/checkpoints

    # AuxOL reproduction, our implementation (R2/R3) on the SAM-H cache
    python scripts/run_stream.py --experiment configs/experiments/auxol_repro_samh.yaml ...

Protocol: each image is scored BEFORE the learner sees its correction (prequential). After the
stream the U-Net is frozen and scored on each external dataset. Outputs go to
results/stream/<experiment>/<stream>/: per-image CSVs, summary.json, running_dice.png, alpha.png
and examples.png. Finished seeds are saved as they end (seedN_summary.json), so a re-run after a
Colab disconnect skips them (--no-resume redoes everything). With compare_with in the experiment (reproduction), also vs_table1.csv.
CodeCarbon appends one row per stream to results/emissions.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinsam.auxol import OnlineLearner, resolve_learner  # noqa: E402
from clinsam.carbon import track  # noqa: E402
from clinsam.data import SegDataset, read_image, read_mask  # noqa: E402
from clinsam.plots import plot_alpha, plot_examples, plot_running_dice  # noqa: E402
from clinsam.sam2_wrapper import backbone_name  # noqa: E402
from clinsam.stream import (Source, across_seeds, build_order, check_cache, evaluate_frozen,  # noqa: E402
                            run_stream, summarise_run)


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def read_csv_rows(path: Path) -> list[dict]:
    def conv(v):
        try:
            return int(v)
        except ValueError:
            try:
                return float(v)
            except ValueError:
                return v
    with open(path, newline="") as f:
        return [{k: conv(v) for k, v in r.items()} for r in csv.DictReader(f)]


def save_masks(masks: dict, path: Path) -> None:
    keys = list(masks)
    arrays = {f"m{i}": masks[k][0] for i, k in enumerate(keys)}
    meta = [[k[0], k[1], list(masks[k][1])] for k in keys]
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)


def load_masks(path: Path) -> dict:
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        return {(ref, name): (z[f"m{i}"], tuple(hw)) for i, (ref, name, hw) in enumerate(meta)}


def make_source(ref: str, data_root: Path, cache_root: Path, bb: str, limit: int | None = None,
                check: bool = True) -> Source:
    src = Source(ref, SegDataset(data_root / ref), cache_root / bb / ref)
    if check:
        check_cache(src, None if limit is None else range(min(limit, len(src.ds))))
    return src


def example_rows(rows, n_best=3, n_worst=1):
    """Images where ours gained most over SAM-in-boxes, plus the biggest loss (honest view)."""
    diff = sorted(rows, key=lambda r: r["gain_dice"])
    return diff[::-1][:n_best] + [r for r in diff[:n_worst] if r["gain_dice"] < 0]


def example_masks(rows, masks):
    """Only the masks the example figure needs. Saving every fused mask would make seed*_masks.npz
    hundreds of MB on large images (ISIC), too big for results/ in git."""
    keep = {(r["dataset"], r["name"]) for r in example_rows(rows)}
    return {k: v for k, v in masks.items() if k in keep}


def pick_examples(rows, masks, sources, n_best=3, n_worst=1):
    by_ref = {s.ref: s for s in sources}
    chosen = example_rows(rows, n_best, n_worst)
    out = []
    from clinsam.cache import box_mask, load_entry
    for r in chosen:
        src = by_ref[r["dataset"]]
        smp = next(s for s in src.ds.samples if s.name == r["name"])
        bits, hw = masks[(r["dataset"], r["name"])]
        ours = np.unpackbits(bits)[: hw[0] * hw[1]].reshape(hw)
        e = load_entry(src.cache_dir, r["name"])
        out.append({"name": r["name"], "image": read_image(smp.image_path), "gt": read_mask(smp.mask_path),
                    "sam": e["sam_mask"], "sambox": box_mask(e), "ours": ours,
                    "sam_dice": r["sam_dice"], "sambox_dice": r["sambox_dice"], "ours_dice": r["ours_dice"]})
    return out


def table1_comparison(summary_seed: dict, compare_with: dict) -> list[dict]:
    """Our per-part Dice/HD (in %, px) next to the base paper's Table I."""
    rows = []
    per = summary_seed["stream"].get("per_dataset", {})
    if not per and len(summary_seed["stream"]) and summary_seed.get("datasets"):
        per = {summary_seed["datasets"][0]: summary_seed["stream"]["all"]}
    for ref, blk in per.items():
        part = ref.split("/")[-1]
        if part not in compare_with:
            continue
        ref_vals = compare_with[part]
        ours_sam = 100 * blk["sam"]["dice"]["mean"]
        ours_aux = 100 * blk["ours"]["dice"]["mean"]
        rows.append({
            "part": part, "n_images": blk["n_images"],
            "sam_dice_ours": round(ours_sam, 2), "sam_dice_table1": ref_vals["sam_dsc"],
            "sam_dice_diff": round(ours_sam - ref_vals["sam_dsc"], 2),
            "auxol_dice_ours": round(ours_aux, 2), "auxol_dice_table1": ref_vals["auxol_dsc"],
            "auxol_dice_diff": round(ours_aux - ref_vals["auxol_dsc"], 2),
            "sam_hd_ours": round(blk["sam"]["hd"]["mean"], 2), "sam_hd_table1": ref_vals["sam_hd"],
            "auxol_hd_ours": round(blk["ours"]["hd"]["mean"], 2), "auxol_hd_table1": ref_vals["auxol_hd"],
            "ours_hd95": round(blk["ours"]["hd95"]["mean"], 2),
        })
    return rows


def run_one_stream(cfg, stream, args, lcfg, bb):
    out_dir = args.results / "stream" / cfg["name"] / stream["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = [make_source(r, args.data_root, args.cache_root, bb, check=False) for r in stream["datasets"]]
    externals = [make_source(r, args.data_root, args.cache_root, bb, args.limit) for r in stream.get("external", [])]
    for r in stream.get("external_optional", []):
        if (args.data_root / r).exists():
            externals.append(make_source(r, args.data_root, args.cache_root, bb, args.limit))
        else:
            print(f"[skip] optional external test {r}: not prepared")
    per_seed, per_seed_rows, first = {}, {}, None
    for seed in stream["seeds"]:
        f_rows, f_sum, f_masks = (out_dir / f"seed{seed}_per_image.csv", out_dir / f"seed{seed}_summary.json",
                                  out_dir / f"seed{seed}_masks.npz")
        if args.resume and f_rows.exists() and f_sum.exists() and f_masks.exists():
            done = json.loads(f_sum.read_text())
            if done.get("limit") == args.limit and done.get("learner") == asdict(lcfg):
                print(f"[resume] {cfg['name']}/{stream['name']} seed {seed}: already done, loading {f_sum.name}")
                rows = read_csv_rows(f_rows)
                per_seed[str(seed)] = done["summary"]
                per_seed_rows[seed] = rows
                if first is None:
                    first = (seed, rows, load_masks(f_masks))
                continue
        order_seed = seed if stream["order"] == "shuffle" else None
        order = build_order(sources, stream["order"], order_seed, limit=args.limit)
        for si, src in enumerate(sources):                  # only the images this run will use
            check_cache(src, [i for s_i, i in order if s_i == si])
        learner = OnlineLearner(lcfg, device=args.device, seed=seed)
        print(f"[stream] {cfg['name']}/{stream['name']} seed {seed}: {len(order)} images, order={stream['order']}")
        rows, masks = run_stream(learner, sources, order, log_every=args.log_every)
        write_csv(rows, f_rows)
        summ = {"stream": summarise_run(rows), "datasets": stream["datasets"], "final_alpha": learner.current_alpha(),
                "external": {}}
        for ext in externals:
            erows = evaluate_frozen(learner, ext, limit=args.limit)
            write_csv(erows, out_dir / f"seed{seed}_external_{ext.ref.replace('/', '_')}.csv")
            summ["external"][ext.ref] = summarise_run(erows)["all"]
            e = summ["external"][ext.ref]
            print(f"  external {ext.ref}: Dice SAM {e['sam']['dice']['mean']:.4f}  "
                  f"SAM-in-boxes {e['sambox']['dice']['mean']:.4f}  ours {e['ours']['dice']['mean']:.4f}")
        a = summ["stream"]["all"]
        print(f"  stream: Dice SAM {a['sam']['dice']['mean']:.4f}  SAM-in-boxes {a['sambox']['dice']['mean']:.4f}  "
              f"ours {a['ours']['dice']['mean']:.4f}  (gain {a['gain_vs_sambox']['dice']['mean']:+.4f})  "
              f"U-Net alone {a['unet']['dice']['mean']:.4f}")
        per_seed[str(seed)] = summ
        per_seed_rows[seed] = rows
        masks = example_masks(rows, masks)
        save_masks(masks, f_masks)
        f_sum.write_text(json.dumps({"limit": args.limit, "learner": asdict(lcfg), "summary": summ}, indent=2))
        if first is None:
            first = (seed, rows, masks)
        if args.ckpt_dir:
            import torch
            ck = args.ckpt_dir / cfg["name"] / stream["name"]
            ck.mkdir(parents=True, exist_ok=True)
            torch.save(learner.state(), ck / f"seed{seed}.pt")

    keys = [("stream", "all", who, m) for who in ("sam", "sambox", "ours") for m in ("dice", "iou", "hd", "hd95")]
    keys.append(("stream", "all", "gain_vs_sambox", "dice"))
    summary = {
        "experiment": cfg["name"], "stream": stream["name"], "backbone": bb, "datasets": stream["datasets"],
        "order": stream["order"], "seeds": stream["seeds"], "limit": args.limit, "learner": asdict(lcfg),
        "protocol": "prequential: each image scored before learning from it; external tests with the U-Net frozen",
        "baselines": {"sam": "SAM whole-image mask, as AuxOL Table I", "sambox": "SAM cut to its boxes = ours at "
                      "alpha 1; gains (gain_vs_sambox) are measured against this"},
        "across_seeds": {"_".join(k[2:]): across_seeds(per_seed, k) for k in keys},
        "external_across_seeds": {
            ext.ref: {f"{who}_dice": across_seeds({s: v["external"] for s, v in per_seed.items()},
                                                  (ext.ref, who, "dice")) for who in ("sam", "sambox", "ours")}
            for ext in externals},
        "per_seed": per_seed,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    title = f"{stream['name']} ({bb})"
    plot_running_dice(per_seed_rows, out_dir / "running_dice.png", f"Running Dice, {title}")
    plot_alpha(first[1], out_dir / "alpha.png", f"Seed {first[0]}")
    ex = pick_examples(first[1], first[2], sources)
    if ex:
        plot_examples(ex, out_dir / "examples.png", f"Examples, {title}, seed {first[0]}")
    if cfg.get("compare_with"):
        cmp_rows = table1_comparison(per_seed[str(first[0])], cfg["compare_with"])
        write_csv(cmp_rows, out_dir / "vs_table1.csv")
        for r in cmp_rows:
            print(f"  {r['part']}: SAM {r['sam_dice_ours']} (Table I {r['sam_dice_table1']}), "
                  f"AuxOL {r['auxol_dice_ours']} (Table I {r['auxol_dice_table1']})")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=Path("/content/drive/MyDrive/clinsam/data"))
    ap.add_argument("--cache-root", type=Path, default=Path("/content/drive/MyDrive/clinsam/cache"))
    ap.add_argument("--ckpt-dir", type=Path, help="save the U-Net after each stream (keep it on Drive, not in git)")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--streams", nargs="+", help="only these stream names")
    ap.add_argument("--seeds", nargs="+", type=int, help="override the seeds")
    ap.add_argument("--limit", type=int, help="only the first N images of each stream/external set (smoke test)")
    ap.add_argument("--device")
    ap.add_argument("--deterministic", action="store_true", help="torch deterministic algorithms (warn only)")
    ap.add_argument("--no-carbon", action="store_true")
    ap.add_argument("--no-resume", dest="resume", action="store_false",
                    help="redo seeds that already finished (default: reuse them after a Colab disconnect)")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--learner-override", type=json.loads, default={},
                    help='JSON overrides, e.g. \'{"unet_base": 8}\'')
    args = ap.parse_args()

    cfg = yaml.safe_load(args.experiment.read_text())
    spec = cfg.get("learner") or {}
    spec = {**({"preset": spec} if isinstance(spec, str) else spec), **args.learner_override}
    lcfg = resolve_learner(spec)
    bb = backbone_name(cfg["backbone"])
    if args.deterministic:
        import os
        import torch
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    carbon_on = cfg.get("carbon", {}).get("enabled", False) and not args.no_carbon
    for stream in cfg["streams"]:
        if args.streams and stream["name"] not in args.streams:
            continue
        if args.seeds:
            stream = {**stream, "seeds": args.seeds}
        with track(f"{cfg['name']}_{stream['name']}", output_dir=args.results, enabled=carbon_on):
            run_one_stream(cfg, stream, args, lcfg, bb)


if __name__ == "__main__":
    main()
