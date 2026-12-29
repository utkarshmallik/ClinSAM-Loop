"""SAM-alone baseline from the cache: Dice, IoU, HD and HD95 per image and mean ± std per dataset.
Runs on CPU once the cache exists.

    python scripts/run_baseline.py --experiment configs/experiments/sam2_baseline.yaml \
        --data-root /content/drive/MyDrive/clinsam/data --cache-root /content/drive/MyDrive/clinsam/cache

Writes results/baseline/<backbone>_<dataset>_per_image.csv and ..._summary.json, plus
results/baseline/<experiment>_table.csv (one row per dataset).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinsam.baseline import evaluate_cached, write_results  # noqa: E402
from clinsam.data import SegDataset  # noqa: E402
from clinsam.sam2_wrapper import backbone_name  # noqa: E402


def run(cfg: dict, data_root: Path, cache_root: Path, datasets: list[str], out_dir: Path) -> list[dict]:
    name = backbone_name(cfg["backbone"])
    table = []
    for ref in datasets:
        ds = SegDataset(data_root / ref)
        rows = evaluate_cached(ds, cache_root / name / ref)
        tag = f"{name}_{ref.replace('/', '_')}"
        s = write_results(rows, out_dir, tag, extra={"experiment": cfg["name"], "backbone": name, "dataset": ref})
        m = s["metrics"]
        print(f"{ref}: n={s['n_images']}  Dice {m['dice']['mean']:.4f} ± {m['dice']['std']:.4f}  "
              f"IoU {m['iou']['mean']:.4f}  HD {m['hd']['mean']:.2f}  HD95 {m['hd95']['mean']:.2f}  "
              f"| cropped to boxes: Dice {s['metrics_cropped_to_boxes']['dice']['mean']:.4f}")
        mb = s["metrics_cropped_to_boxes"]
        table.append({"experiment": cfg["name"], "backbone": name, "dataset": ref, "n": s["n_images"],
                      **{f"{k}_{st}": round(m[k][st], 6) for k in ("dice", "iou", "hd", "hd95")
                         for st in ("mean", "std")},
                      **{f"box_{k}_{st}": round(mb[k][st], 6) for k in ("dice", "iou", "hd", "hd95")
                         for st in ("mean", "std")}})
    with open(out_dir / f"{cfg['name']}_table.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(table[0]))
        wr.writeheader()
        wr.writerows(table)
    return table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=Path("/content/drive/MyDrive/clinsam/data"))
    ap.add_argument("--cache-root", type=Path, default=Path("/content/drive/MyDrive/clinsam/cache"))
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "baseline")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.experiment.read_text())
    run(cfg, args.data_root, args.cache_root, args.datasets or cfg["datasets"], args.out)


if __name__ == "__main__":
    main()
