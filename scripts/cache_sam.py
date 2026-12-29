"""Run frozen SAM (SAM 2.1 or SAM-H) once per image and cache its box-prompt logits. Needs a GPU (Colab).

    python scripts/cache_sam.py --experiment configs/experiments/sam2_baseline.yaml \
        --data-root /content/drive/MyDrive/clinsam/data --cache-root /content/drive/MyDrive/clinsam/cache

    # SAM-H for the AuxOL reproduction (checkpoint in --weights-dir)
    python scripts/cache_sam.py --experiment configs/experiments/auxol_repro_samh.yaml \
        --weights-dir /content/drive/MyDrive/clinsam/weights --data-root ... --cache-root ...

Cache folders: <cache-root>/<backbone>/<dataset>/<image>.npz. Re-running skips cached images,
so it is safe to restart after a Colab disconnect. A copy of each meta.json goes to results/cache/.
CodeCarbon adds one row per run to <emissions-dir>/emissions.csv (default results/).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinsam.cache import cache_dataset  # noqa: E402
from clinsam.carbon import track  # noqa: E402
from clinsam.data import SegDataset  # noqa: E402
from clinsam.sam2_wrapper import SamBoxSegmenter  # noqa: E402


def run(cfg: dict, seg: SamBoxSegmenter, data_root: Path, cache_root: Path, datasets: list[str],
        limit: int | None, overwrite: bool, results_dir: Path | None) -> dict:
    metas = {}
    for ref in datasets:
        ds = SegDataset(data_root / ref)
        cdir = cache_root / seg.name / ref
        print(f"[cache] {seg.name} on {ref}: {len(ds)} images -> {cdir}")
        meta = cache_dataset(seg, ds, cdir, min_box_size=cfg["boxes"]["min_size"], limit=limit,
                             overwrite=overwrite)
        meta["experiment"] = cfg["name"]
        meta["dataset"] = ref
        print(f"  done: {meta['newly_cached']} new, {meta['already_cached']} already cached, "
              f"{meta['images_without_box']} without a box, {meta['seconds']} s")
        if results_dir:
            out = results_dir / f"{seg.name}_{ref.replace('/', '_')}_meta.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(meta, indent=2))
        metas[ref] = meta
    return metas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=Path("/content/drive/MyDrive/clinsam/data"))
    ap.add_argument("--cache-root", type=Path, default=Path("/content/drive/MyDrive/clinsam/cache"))
    ap.add_argument("--weights-dir", type=Path, default=Path("/content/drive/MyDrive/clinsam/weights"))
    ap.add_argument("--datasets", nargs="+", help="override the experiment's dataset list")
    ap.add_argument("--limit", type=int, help="only the first N images (smoke test)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results" / "cache")
    ap.add_argument("--device")
    ap.add_argument("--emissions-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--no-carbon", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.experiment.read_text())
    datasets = args.datasets or cfg["datasets"]
    with track(f"cache_{cfg['name']}_{'+'.join(d.replace('/', '_') for d in datasets)}",
               output_dir=args.emissions_dir, enabled=not args.no_carbon):
        seg = SamBoxSegmenter.from_config(cfg["backbone"], weights_dir=str(args.weights_dir), device=args.device)
        run(cfg, seg, args.data_root, args.cache_root, datasets, args.limit, args.overwrite, args.results_dir)


if __name__ == "__main__":
    main()
