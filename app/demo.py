"""ClinSAM-Loop demo (Gradio) for the review.

Tab 1, "Segment": pick a dataset image (its box comes from the ground truth) or upload your own
image and type a box. Shows SAM 2's outline and the ClinSAM-Loop outline (SAM 2 fused with a
U-Net saved after an online stream), with their Dice.
Tab 2, "Replay the stream": replays a finished online stream from results/: running Dice of SAM
and ClinSAM-Loop up to any image, and the alpha used.

On Colab (GPU), after the stream has run with --ckpt-dir:

    python app/demo.py --ckpt /content/drive/MyDrive/clinsam/checkpoints/clinsam_sam2/kvasir/seed0.pt \
        --data-root /content/drive/MyDrive/clinsam/data --dataset kvasir \
        --results /content/drive/MyDrive/clinsam/results --share

Without --ckpt the demo still runs and shows SAM 2 only. The U-Net is frozen here: the demo
never learns, so what it shows is the state at the end of the stream.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinsam.auxol import LearnerConfig, OnlineLearner  # noqa: E402
from clinsam.cache import box_mask  # noqa: E402
from clinsam.data import SegDataset, boxes_from_mask, crop  # noqa: E402
from clinsam.metrics import dice  # noqa: E402
from clinsam.sam2_wrapper import merged_mask  # noqa: E402

GT_COLOUR = (255, 212, 0)      # yellow
SAM_COLOUR = (255, 77, 77)     # red
OURS_COLOUR = (51, 221, 102)   # green


# ----------------------------------------------------------------------------- logic (tested on CPU)


def load_learner(ckpt: str | Path, device: str | None = None) -> OnlineLearner:
    """Rebuild the frozen learner (U-Net weights + alpha history) saved by run_stream.py --ckpt-dir."""
    import torch
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    lr = OnlineLearner(LearnerConfig(**state["config"]), device=device)
    lr.load_state(state)
    return lr


def parse_box(text: str) -> tuple[int, int, int, int]:
    """'x1, y1, x2, y2' in pixels -> box tuple (x2, y2 exclusive)."""
    vals = [int(round(float(v))) for v in text.replace(";", ",").split(",") if v.strip()]
    if len(vals) != 4 or vals[2] <= vals[0] or vals[3] <= vals[1]:
        raise ValueError("box must be 'x1, y1, x2, y2' with x2 > x1 and y2 > y1")
    return tuple(vals)


def segment(seg, learner: OnlineLearner | None, image: np.ndarray, boxes) -> dict:
    """SAM (whole mask), SAM cut to the boxes and, with a learner, the fused ClinSAM-Loop mask."""
    h, w = image.shape[:2]
    boxes = [(max(0, x1), max(0, y1), min(w, x2), min(h, y2)) for x1, y1, x2, y2 in boxes]
    preds = seg.predict_boxes(image, boxes)
    entry = {"hw": (h, w), "boxes": [p.box for p in preds], "logits": [crop(p.logits, p.box) for p in preds],
             "sam_mask": merged_mask(preds, (h, w))}
    out = {"boxes": entry["boxes"], "sam": entry["sam_mask"], "sambox": box_mask(entry), "ours": None, "alpha": None}
    if learner is not None:
        res = learner.process(image, entry, learn=False)
        out["ours"] = res["fused"]
        out["alpha"] = learner.current_alpha()
    return out


def overlay(image: np.ndarray, layers: list[tuple[np.ndarray | None, tuple[int, int, int]]],
            boxes=(), thickness: int | None = None) -> np.ndarray:
    """Draw mask outlines (and boxes, thin white) on a copy of the image."""
    img = np.ascontiguousarray(image.copy())
    t = thickness or max(2, round(max(img.shape[:2]) / 300))
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), (255, 255, 255), max(1, t // 2))
    for mask, colour in layers:
        if mask is None or not mask.any():
            continue
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, contours, -1, colour, t)
    return img


def report(res: dict, gt: np.ndarray | None) -> str:
    """Markdown with the Dice values. With a ground truth: each vs GT. Without: SAM vs ours agreement."""
    lines = []
    if gt is not None:
        lines.append(f"- **SAM 2 alone** (red): Dice vs ground truth **{dice(res['sambox'], gt):.3f}** "
                     f"(cut to the box; whole mask {dice(res['sam'], gt):.3f})")
        if res["ours"] is not None:
            lines.append(f"- **ClinSAM-Loop** (green): Dice vs ground truth **{dice(res['ours'], gt):.3f}**")
        lines.append("- Yellow = ground truth.")
    elif res["ours"] is not None:
        lines.append(f"- No ground truth for an uploaded image. Agreement between SAM 2 (red) and "
                     f"ClinSAM-Loop (green): Dice **{dice(res['sambox'], res['ours']):.3f}**")
    if res["ours"] is None:
        lines.append("- No U-Net checkpoint loaded (--ckpt), so only SAM 2 is shown.")
    else:
        lines.append(f"- alpha = {res['alpha']:.2f} (1 = SAM 2 only, 0 = U-Net only), fixed at its value at the end "
                     "of the stream. The U-Net does not learn in the demo.")
    return "\n".join(lines)


def list_streams(results: Path) -> list[str]:
    """'experiment/stream' folders under results/stream that have per-image results."""
    base = results / "stream"
    if not base.exists():
        return []
    return sorted({f"{p.parent.parent.name}/{p.parent.name}" for p in base.glob("*/*/seed*_per_image.csv")})


def load_stream_rows(results: Path, stream: str) -> list[dict]:
    """Per-image rows of the first seed of a stream (sorted seeds)."""
    import csv
    files = sorted((results / "stream" / stream).glob("seed*_per_image.csv"), key=lambda p: int(p.name[4:].split("_")[0]))
    with open(files[0], newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def replay_figure(rows: list[dict], t: int):
    """Running mean Dice up to image t (1-based) and the alpha used, as a matplotlib figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = max(1, min(int(t), len(rows)))
    x = np.arange(1, t + 1)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for key, colour, label in (("sam_dice", "#7a7a7a", "SAM alone (whole mask)"),
                               ("sambox_dice", "#e08a1e", "SAM alone, cut to boxes"),
                               ("ours_dice", "#1f6fb4", "ClinSAM-Loop")):
        if key in rows[0]:
            v = np.array([r[key] for r in rows[:t]], float)
            a1.plot(x, np.cumsum(v) / x, color=colour, lw=2, label=label)
    a1.set_ylabel("Running mean Dice")
    a1.grid(alpha=0.3)
    a1.legend(loc="lower right", title="Legend", fontsize=8)
    a2.plot(x, [r["alpha"] for r in rows[:t]], color="#1f6fb4", lw=1, label="alpha used")
    a2.set_ylim(-0.05, 1.05)
    a2.set_ylabel("alpha")
    a2.set_xlabel("Image index in the stream")
    a2.grid(alpha=0.3)
    a2.legend(loc="upper right", fontsize=8)
    fig.suptitle(f"Stream replay: first {t} of {len(rows)} images (each scored before learning from it)", fontsize=10)
    fig.tight_layout()
    return fig


def stream_note(results: Path, stream: str) -> str:
    f = results / "stream" / stream / "summary.json"
    if not f.exists():
        return ""
    s = json.loads(f.read_text())
    a = s["across_seeds"]
    lines = [f"**{stream}**: {s['per_seed'][next(iter(s['per_seed']))]['stream']['all']['n_images']} images, "
             f"{len(s['seeds'])} stream order(s), mean ± std over orders:"]
    for key, name in (("sam_dice", "SAM alone (whole mask)"), ("sambox_dice", "SAM alone, cut to boxes"),
                      ("ours_dice", "ClinSAM-Loop")):
        if key in a:
            lines.append(f"- {name}: Dice {a[key]['mean']:.4f} ± {a[key]['std']:.4f}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- UI


def build_ui(seg, learner, ds: SegDataset | None, results: Path):
    import gradio as gr

    names = ds.names() if ds is not None else []

    def run_dataset(name):
        if not name:
            return None, "Pick an image."
        s = ds.load(names.index(name))
        boxes = boxes_from_mask(s["mask"], min_size=16)
        if not boxes:
            return s["image"], "This image has no lesion of 16 px or more, so there is no box."
        res = segment(seg, learner, s["image"], boxes)
        img = overlay(s["image"], [(s["mask"], GT_COLOUR), (res["sambox"], SAM_COLOUR), (res["ours"], OURS_COLOUR)],
                      res["boxes"])
        return img, report(res, s["mask"])

    def run_upload(image, box_text):
        if image is None:
            return None, "Upload an image first."
        try:
            box = parse_box(box_text)
        except ValueError as e:
            return image, str(e)
        res = segment(seg, learner, np.asarray(image, dtype=np.uint8)[..., :3], [box])
        img = overlay(image, [(res["sambox"], SAM_COLOUR), (res["ours"], OURS_COLOUR)], res["boxes"])
        return img, report(res, None)

    def replay(stream, t):
        if not stream:
            return None, "No finished stream in results/stream yet."
        rows = load_stream_rows(results, stream)
        t = int(t)
        r = rows[min(max(t, 1), len(rows)) - 1]
        info = (f"Image {t}: {r['name']} ({r['dataset']}). Dice: SAM cut to boxes "
                f"{r.get('sambox_dice', float('nan')):.3f}, ClinSAM-Loop {r['ours_dice']:.3f}, alpha {r['alpha']:.2f}")
        return replay_figure(rows, t), stream_note(results, stream) + "\n\n" + info

    streams = list_streams(results)
    with gr.Blocks(title="ClinSAM-Loop demo") as demo:
        gr.Markdown("# ClinSAM-Loop\nFrozen SAM 2 + a small U-Net that learned online from corrections "
                    "(Sprint 1: ground-truth corrections, simulated clinician). Red = SAM 2 alone, green = "
                    "ClinSAM-Loop, yellow = ground truth, white = box prompt.")
        with gr.Tab("Segment"):
            if names:
                with gr.Row():
                    pick = gr.Dropdown(names, label="Dataset image (box from the ground truth)")
                    go = gr.Button("Segment")
                with gr.Row():
                    out_img = gr.Image(label="Outlines")
                    out_txt = gr.Markdown()
                go.click(run_dataset, pick, [out_img, out_txt])
            gr.Markdown("### Or upload an image and type a box")
            with gr.Row():
                up = gr.Image(type="numpy", label="Image")
                box_in = gr.Textbox(label="Box x1, y1, x2, y2 (pixels)", value="50, 50, 200, 200")
            go2 = gr.Button("Segment upload")
            with gr.Row():
                up_img = gr.Image(label="Outlines")
                up_txt = gr.Markdown()
            go2.click(run_upload, [up, box_in], [up_img, up_txt])
        with gr.Tab("Replay the stream"):
            st = gr.Dropdown(streams, value=streams[0] if streams else None, label="Stream (results/stream)")
            t = gr.Slider(1, 2000, value=50, step=1, label="Show the stream up to image")
            fig = gr.Plot()
            note = gr.Markdown()
            for ev in (st.change, t.release):
                ev(replay, [st, t], [fig, note])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-id", default="facebook/sam2.1-hiera-small")
    ap.add_argument("--ckpt", type=Path, help="U-Net checkpoint saved by run_stream.py --ckpt-dir")
    ap.add_argument("--data-root", type=Path)
    ap.add_argument("--dataset", default="kvasir", help="dataset folder under --data-root to pick images from")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--device")
    ap.add_argument("--share", action="store_true", help="public Gradio link (needed on Colab)")
    args = ap.parse_args()

    from clinsam.sam2_wrapper import SamBoxSegmenter
    seg = SamBoxSegmenter.from_sam2(args.model_id, args.device)
    learner = load_learner(args.ckpt, args.device) if args.ckpt else None
    ds = SegDataset(args.data_root / args.dataset) if args.data_root else None
    build_ui(seg, learner, ds, args.results).launch(share=args.share)


if __name__ == "__main__":
    main()
