"""Prepare datasets that are already downloaded (and unzipped) into a Google Drive folder.

Usage (from the repo root):

    # one dataset from its config file
    python scripts/prepare_data.py --config configs/datasets/kvasir.yaml \
        --raw-root /content/drive/MyDrive/clinsam/raw --data-root /content/drive/MyDrive/clinsam/data

    # every enabled config in configs/datasets/ (missing raw folders are skipped with a message)
    python scripts/prepare_data.py --all --raw-root ... --data-root ...

    # explicit paths, no config
    python scripts/prepare_data.py --kind kvasir --src <raw folder> --out <output folder>

Each run writes manifest.csv and summary.json next to the data. With --summary-dir, a copy of
summary.json is also written there (use results/data so the counts are committed as evidence).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinsam.prepare import prepare, prepare_pranet  # noqa: E402


def run_config(cfg_path: Path, raw_root: Path, data_root: Path, overwrite: bool,
               summary_dir: Path | None, skip_missing: bool) -> None:
    cfg = yaml.safe_load(cfg_path.read_text())
    if not cfg.get("enabled", True) and skip_missing:
        print(f"[skip] {cfg['name']}: disabled for this sprint ({cfg.get('disabled_reason', 'see config')})")
        return
    src = raw_root / cfg["raw_subdir"]
    if not src.exists():
        msg = f"[skip] {cfg['name']}: raw folder not found: {src}"
        if skip_missing:
            print(msg)
            return
        raise FileNotFoundError(msg)
    for fmt, out_sub in cfg["outputs"].items():
        out = data_root / out_sub
        print(f"[prepare] {cfg['name']} ({fmt}) {src} -> {out}")
        if cfg["kind"] == "pranet":
            res = prepare_pranet(src, out, fmt=fmt, parts=cfg.get("parts"),
                                 expected=cfg.get("expected_count"), overwrite=overwrite)
            summaries = {f"{cfg['name']}_{p}_{fmt}": s for p, s in res.items()}
        else:
            s = prepare(src, out, kind=cfg["kind"], fmt=fmt, expected_count=cfg.get("expected_count"),
                        overwrite=overwrite, dataset_name=cfg["name"],
                        expected_hw=tuple(cfg["expected_hw"]) if cfg.get("expected_hw") else None)
            summaries = {f"{cfg['name']}_{fmt}": s}
        for key, s in summaries.items():
            _report(key, s)
            if summary_dir:
                summary_dir.mkdir(parents=True, exist_ok=True)
                (summary_dir / f"{key}.json").write_text(json.dumps(s, indent=2))


def _report(key: str, s: dict) -> None:
    exp = f" / expected {s['expected_count']}" if s.get("expected_count") else ""
    print(f"  {key}: {s['count']} samples{exp}, {s['multi_object_images']} with >1 object, sizes {s['sizes']}")
    for w in s["warnings"][:10]:
        print(f"    warning: {w}")
    if len(s["warnings"]) > 10:
        print(f"    ... {len(s['warnings']) - 10} more warnings in summary.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, help="one YAML file from configs/datasets/")
    ap.add_argument("--all", action="store_true", help="run every YAML in configs/datasets/")
    ap.add_argument("--raw-root", type=Path, default=Path("/content/drive/MyDrive/clinsam/raw"))
    ap.add_argument("--data-root", type=Path, default=Path("/content/drive/MyDrive/clinsam/data"))
    ap.add_argument("--kind", help="dataset kind for explicit mode (kvasir, cvc_clinicdb, isic2018_train, "
                                   "isic2018_val, isic2018_test, isic2018_valtest, ph2, ph2_kaggle, generic, pranet)")
    ap.add_argument("--src", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--format", default="clinsam", choices=["clinsam", "auxol"])
    ap.add_argument("--expected", type=int)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--summary-dir", type=Path)
    args = ap.parse_args()

    if args.all or args.config:
        cfgs = sorted((ROOT / "configs" / "datasets").glob("*.yaml")) if args.all else [args.config]
        for c in cfgs:
            run_config(c, args.raw_root, args.data_root, args.overwrite, args.summary_dir,
                       skip_missing=args.all)
        return

    if not (args.kind and args.src and args.out):
        ap.error("give --config, --all, or all of --kind --src --out")
    if args.kind == "pranet":
        res = prepare_pranet(args.src, args.out, fmt=args.format, overwrite=args.overwrite)
        for p, s in res.items():
            _report(p, s)
    else:
        _report(args.kind, prepare(args.src, args.out, kind=args.kind, fmt=args.format,
                                   expected_count=args.expected, overwrite=args.overwrite))


if __name__ == "__main__":
    main()
