"""Architecture diagrams (PNG, each with a legend) for 05_Architecture_Document.docx.

    python docs/review1/tools/make_diagrams.py      -> docs/review1/figures/*.png

Drawn with matplotlib from the actual module, class and function names in src/clinsam/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})

C = {  # colour per kind of element
    "data": "#DDEBF7", "frozen": "#F8CBAD", "learn": "#C6E0B4", "eval": "#FFE699", "io": "#E7E6E6",
    "future": "#FFFFFF", "infra": "#D9E1F2", "actor": "#FFF2CC",
}
EDGE = "#404040"


def canvas(w=12, h=7, ymax=None):
    """Drawing units: x 0-100, y 0-ymax (default keeps the aspect of a w x h figure)."""
    if ymax is not None:
        h = w * ymax / 100
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100 * h / w)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, kind="io", dashed=False, fs=8, bold=False, align="center"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8", fc=C[kind], ec=EDGE,
                       lw=1.0, ls="--" if dashed else "-")
    ax.add_patch(p)
    tx = x + w / 2 if align == "center" else x + 0.8
    ax.text(tx, y + h / 2, text, ha=align, va="center", fontsize=fs, fontweight="bold" if bold else "normal",
            wrap=True)
    return (x, y, w, h)


def arrow(ax, p, q, label="", dashed=False, colour=EDGE, fs=7, rad=0.0, lw=1.1, lpos=0.5, loff=(0, 1.2)):
    a = FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, color=colour, lw=lw,
                        ls="--" if dashed else "-", connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(a)
    if label:
        mx, my = p[0] + (q[0] - p[0]) * lpos + loff[0], p[1] + (q[1] - p[1]) * lpos + loff[1]
        ax.text(mx, my, label, ha="center", va="bottom", fontsize=fs, color=colour,
                bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))


def mid(b, side):
    x, y, w, h = b
    return {"l": (x - 0.3, y + h / 2), "r": (x + w + 0.3, y + h / 2), "t": (x + w / 2, y + h + 0.3),
            "b": (x + w / 2, y - 0.3)}[side]


def legend(ax, items, loc="lower right", title="Legend", ncol=1):
    handles = []
    for kind, label in items:
        if kind.startswith("line"):
            ls = "--" if kind == "line-dashed" else "-"
            handles.append(Line2D([0], [0], color=EDGE, ls=ls, lw=1.2, label=label))
        else:
            dashed = kind.endswith("-dashed")
            handles.append(Patch(fc=C[kind.replace("-dashed", "")], ec=EDGE, ls="--" if dashed else "-", label=label))
    # always below the drawing, so it never covers it
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), title=title, fontsize=7,
              title_fontsize=8, frameon=True, ncol=max(ncol, min(4, len(handles))))


def save(fig, name, title):
    fig.suptitle(title, fontsize=11, fontweight="bold", y=0.99)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return OUT / name


# ----------------------------------------------------------------------------- HLD


def hld():
    fig, ax = canvas(12, 7.4)
    # layers
    for y, h, name in ((47, 13, "Data layer"), (30, 14, "Model layer"), (11, 16, "Evaluation & output layer")):
        ax.add_patch(FancyBboxPatch((1, y), 98, h, boxstyle="round,pad=0.2", fc="#FAFAFA", ec="#BFBFBF", lw=0.8))
        ax.text(2, y + h - 1.6, name, fontsize=8, fontstyle="italic", color="#595959")
    ds = box(ax, 3, 49, 17, 7, "Public datasets\nKvasir-SEG, PraNet test,\nISIC 2018 val+test, (PH2)", "io")
    prep = box(ax, 25, 49, 16, 7, "Data pipeline\nprepare.py · data.py\n(layout, 0/1 masks, boxes)", "data")
    sam = box(ax, 46, 49, 16, 7, "Frozen SAM 2.1-small\n(SAM-H for reproduction)\nbox prompt → logits", "frozen")
    cache = box(ax, 67, 49, 15, 7, "Logits cache\ncache.py (.npz on Drive)\nrun once, reuse", "data")
    learner = box(ax, 30, 32, 26, 9, "Online learner (AuxOL-style)\nauxol.py + unet.py\nU-Net · logit fusion · adaptive α · online batch", "learn")
    corr = box(ax, 4, 32, 20, 9, "Correction\n(Sprint 1: ground truth =\nsimulated clinician)", "actor")
    fut = box(ax, 62, 32, 34, 9, "Sprint 2–3 (planned)\nconfidence score · selective review ·\nclick corrections · heatmap · dashboard", "future", dashed=True)
    stream = box(ax, 4, 13, 22, 10, "Stream runner\nstream.py · run_stream.py\nprequential, 3 seeds,\nexternal test", "eval")
    met = box(ax, 31, 13, 15, 10, "Metrics\nmetrics.py\nDice · IoU · HD · HD95", "eval")
    res = box(ax, 51, 13, 20, 10, "results/ (CSV, JSON, PNG)\nbaseline · stream · repro\nemissions.csv (CodeCarbon)", "io")
    demo = box(ax, 76, 13, 20, 10, "Gradio demo\napp/demo.py\nsegment + stream replay", "io")
    arrow(ax, mid(ds, "r"), mid(prep, "l"), "raw files")
    arrow(ax, mid(prep, "r"), mid(sam, "l"), "image + boxes")
    arrow(ax, mid(sam, "r"), mid(cache, "l"), "logits")
    arrow(ax, (74, 48.7), (50, 41.3), "SAM logits per box", lpos=0.35)
    arrow(ax, mid(corr, "r"), mid(learner, "l"), "after scoring")
    arrow(ax, (43, 31.7), (16, 23.3), "fused mask", lpos=0.45)
    arrow(ax, mid(stream, "r"), mid(met, "l"))
    arrow(ax, mid(met, "r"), mid(res, "l"))
    arrow(ax, mid(res, "r"), mid(demo, "l"))
    arrow(ax, mid(learner, "r"), mid(fut, "l"), dashed=True, label="extends")
    legend(ax, [("data", "data handling"), ("frozen", "frozen foundation model (no training)"),
                ("learn", "trained online"), ("eval", "evaluation"), ("io", "input / output"),
                ("actor", "external actor"), ("future-dashed", "later sprint"), ("line", "data flow"),
                ("line-dashed", "planned extension")], loc="upper right", ncol=3)
    return save(fig, "fig1_hld.png", "Figure 1. High-level design of ClinSAM-Loop (Sprint 1 scope)")


# ----------------------------------------------------------------------------- LLD


def lld():
    fig, ax = canvas(12, 8)
    y0 = 50
    steps = [
        ("Box crop\ncrop(image, box)", "data"),
        ("4-ch input\nRGB + SAM mask>0.5\n(0/255), resize 128\nmake_input()", "data"),
        ("U-Net forward\n(on the batch of\nk ≤ 32 crops)", "learn"),
        ("Current output u\n(before step)\n→ resize to crop", "learn"),
        ("Fuse\nσ(α·s + (1−α)·u)\nα = mean of last 5\nbest α (1 for first 5)", "eval"),
        ("Paste into image\nunion of boxes\n→ prediction", "eval"),
    ]
    bs = []
    for i, (t, k) in enumerate(steps):
        bs.append(box(ax, 2 + i * 16.3, y0, 14, 12, t, k, fs=7.5))
    for a, b in zip(bs, bs[1:]):
        arrow(ax, mid(a, "r"), mid(b, "l"))
    score = box(ax, 84, 32, 14, 10, "SCORE\n(prequential)\nDice, IoU, HD,\nHD95 vs GT", "eval", bold=False)
    arrow(ax, mid(bs[5], "b"), mid(score, "t"), "score first")
    gt = box(ax, 2, 32, 14, 10, "Correction\n(ground-truth crop,\nresized 128, ≥ 0.5)\nmake_target()", "actor")
    batch = box(ax, 20, 32, 16, 10, "Online batch\nFIFO: drop oldest\nwhen 32 (code)\n[lowest-loss: paper]", "learn")
    loss = box(ax, 40, 32, 16, 10, "Loss\nstructure_code:\nBCE (batch mean)\n+ weighted IoU", "learn")
    opt = box(ax, 60, 32, 16, 10, "AdamW step\nlr 5e-4, wd 5e-4\n1 step per box", "learn")
    arrow(ax, mid(gt, "r"), mid(batch, "l"), "(x, y) added")
    arrow(ax, mid(batch, "r"), mid(loss, "l"))
    arrow(ax, mid(loss, "r"), mid(opt, "l"))
    arrow(ax, (68, 42.3), (37, 51.7), "updated weights used\nfor the NEXT box", dashed=True, lpos=0.5, loff=(0, -1))
    alpha = box(ax, 20, 12, 30, 10, "Best α for this box\ngrid α ∈ {0, 0.05, …, 1}: max soft Dice of\nσ(α·s + (1−α)·u) vs correction → store", "eval")
    arrow(ax, mid(gt, "b"), (25, 22.3), dashed=False)
    arrow(ax, mid(alpha, "r"), (73, 51.7), "used by the next boxes", dashed=True, rad=0.25, lpos=0.35)
    ax.text(56, 15, "Order inside OnlineLearner.process() for each box:\n1. forward pass on batch (incl. current crop)\n"
            "2. take current output u (before the step)\n3. loss → AdamW step\n4. best α from u and the correction\n"
            "5. fuse with α from PREVIOUS boxes → prediction\nThe prediction never uses this box's correction.",
            fontsize=7.5, va="center", bbox=dict(fc="white", ec="#BFBFBF"))
    legend(ax, [("data", "input preparation"), ("learn", "trained part (U-Net)"), ("eval", "fusion / scoring"),
                ("actor", "correction (simulated clinician)"), ("line", "data flow"),
                ("line-dashed", "state carried to later boxes")], loc="upper right", ncol=3)
    return save(fig, "fig2_lld.png", "Figure 2. Low-level design: one box through the online learner (auxol.py)")


# ----------------------------------------------------------------------------- use case


def usecase():
    fig, ax = canvas(11, ymax=90)
    ax.add_patch(FancyBboxPatch((22, 3), 56, 83, boxstyle="round,pad=0.3", fc="#FCFCFC", ec=EDGE))
    ax.text(50, 84, "ClinSAM-Loop system", ha="center", fontsize=9, fontweight="bold")

    def actor(x, y, name):
        ax.add_patch(plt.Circle((x, y + 6), 1.6, fc=C["actor"], ec=EDGE))
        ax.plot([x, x], [y + 4.4, y], color=EDGE)
        ax.plot([x - 2.2, x + 2.2], [y + 2.8, y + 2.8], color=EDGE)
        ax.plot([x, x - 2], [y, y - 3], color=EDGE)
        ax.plot([x, x + 2], [y, y - 3], color=EDGE)
        ax.text(x, y - 5, name, ha="center", fontsize=8)

    def uc(x, y, t, dashed=False):
        ax.add_patch(Ellipse((x, y), 24, 6.6, fc=C["future"] if dashed else C["learn"], ec=EDGE,
                             ls="--" if dashed else "-"))
        ax.text(x, y, t, ha="center", va="center", fontsize=7.3)
        return (x, y)

    actor(8, 60, "Researcher\n(Utkarsh, Srishti)")
    actor(8, 22, "Simulated clinician\n(ground truth)")
    actor(92, 60, "Review panel /\nviewer")
    actor(92, 20, "Clinician\n(Sprint 3)")
    ucs = {
        "prep": uc(36, 76, "Prepare datasets"), "cache": uc(36, 67, "Cache SAM logits"),
        "base": uc(36, 58, "Score SAM baseline"), "stream": uc(36, 49, "Run online stream"),
        "repro": uc(36, 40, "Reproduce AuxOL (SAM-H)"), "ext": uc(64, 49, "Evaluate external test"),
        "corr": uc(36, 27, "Provide correction"), "carbon": uc(64, 67, "Log energy (CodeCarbon)"),
        "demo": uc(64, 58, "View demo / replay stream"),
        "flag": uc(64, 27, "Flag uncertain cases", True), "click": uc(64, 18, "Correct with clicks", True),
        "dash": uc(64, 9, "Use web dashboard", True),
    }
    for k in ("prep", "cache", "base", "stream", "repro"):
        ax.plot([10.5, ucs[k][0] - 12], [62, ucs[k][1]], color=EDGE, lw=0.8)
    ax.plot([10.5, ucs["corr"][0] - 12], [24, ucs["corr"][1]], color=EDGE, lw=0.8)
    for k in ("demo",):
        ax.plot([89.5, ucs[k][0] + 12], [62, ucs[k][1]], color=EDGE, lw=0.8)
    for k in ("click", "dash"):
        ax.plot([89.5, ucs[k][0] + 12], [22, ucs[k][1]], color=EDGE, lw=0.8, ls="--")
    arrow(ax, (48, 49), (52, 49), "«include»", dashed=True, fs=6)
    arrow(ax, (48, 67), (52, 67), "«include»", dashed=True, fs=6)
    arrow(ax, (36, 36.6), (36, 30.4), "«include»", dashed=True, fs=6, lpos=0.5, loff=(5, -1))
    arrow(ax, (24.2, 48), (24.6, 28.5), "«include»", dashed=True, fs=6, rad=0.35, lpos=0.5, loff=(-3.5, 0))
    arrow(ax, (52, 27), (48, 27), "«extend»", dashed=True, fs=6)
    legend(ax, [("learn", "use case in Sprint 1"), ("future-dashed", "use case in a later sprint"),
                ("actor", "actor"), ("line", "association"), ("line-dashed", "«include» / «extend» / planned")],
           loc="lower left")
    return save(fig, "fig3_usecase.png", "Figure 3. Use case diagram")


# ----------------------------------------------------------------------------- class


def classes():
    fig, ax = canvas(12.5, 8.6)

    def cls(x, y, w, name, attrs, methods, kind="learn"):
        lh = 2.35
        h = (1 + len(attrs) + len(methods)) * lh + 1.6
        ax.add_patch(plt.Rectangle((x, y - h), w, h, fc="white", ec=EDGE))
        ax.add_patch(plt.Rectangle((x, y - lh - 0.6), w, lh + 0.6, fc=C[kind], ec=EDGE))
        ax.text(x + w / 2, y - lh / 2 - 0.3, name, ha="center", va="center", fontsize=8, fontweight="bold")
        yy = y - lh - 1.6
        for a in attrs:
            ax.text(x + 0.6, yy, a, fontsize=6.6, va="center"); yy -= lh
        ax.plot([x, x + w], [yy + lh / 2 + 0.2] * 2, color=EDGE, lw=0.6)
        for m in methods:
            ax.text(x + 0.6, yy, m, fontsize=6.6, va="center"); yy -= lh
        return (x, y - h, w, h)

    seg = cls(1, 66, 23, "SegDataset (data.py)", ["root, samples: list[Sample]"], ["names()", "load(i) → image, mask"], "data")
    smp = cls(1, 49, 23, "Sample (data.py)", ["name, image_path, mask_path"], [], "data")
    sam = cls(27, 66, 25, "SamBoxSegmenter (sam2_wrapper.py)", ["predictor: SAM2ImagePredictor |", "   SamPredictor (frozen)", "name"],
              ["from_sam2(model_id)", "from_sam1(checkpoint)", "predict_boxes(image, boxes)", "   → list[BoxPrediction]"], "frozen")
    bp = cls(27, 40, 25, "BoxPrediction", ["box, logits (H×W), score"], [], "frozen")
    cfg = cls(55, 66, 21, "LearnerConfig (auxol.py)", ["fourth_channel, crop_size,", "crop_resize, loss,", "replacement, batch_size,",
              "lr, weight_decay, alpha_k"], ["in_channels", "PRESETS: auxol_code |", "   auxol_paper"], "learn")
    ol = cls(78, 66, 21, "OnlineLearner (auxol.py)", ["cfg, net: UNet, opt: AdamW", "batch_x, batch_y,", "best_alphas"],
             ["make_input(), make_target()", "process(image, entry,", "   gt, learn) → masks", "current_alpha()", "state(), load_state()"], "learn")
    un = cls(78, 30, 21, "UNet (unet.py)", ["inc, down1-4: Down", "up1-4: Up, outc"], ["forward(x) → logits"], "learn")
    src = cls(1, 36, 20, "Source (stream.py)", ["ref, ds: SegDataset,", "cache_dir"], [], "eval")
    fns = box(ax, 1, 2, 51, 20, "Module functions (no classes)\n"
              "cache.py: cache_dataset(), load_entry(), box_mask()\n"
              "metrics.py: dice(), iou(), hd(), hd95(), all_metrics()\n"
              "stream.py: build_order(), run_stream(), evaluate_frozen(), summarise_run()\n"
              "baseline.py: evaluate_cached() · plots.py · carbon.py: track()",
              "io", fs=7.2, align="left")
    # relations
    def rel(p, q, lab, style="-", head="-|>"):
        a = FancyArrowPatch(p, q, arrowstyle=head, mutation_scale=10, color=EDGE, lw=0.9, ls=style)
        ax.add_patch(a)
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.8, lab, fontsize=6.5, ha="center",
                bbox=dict(fc="white", ec="none", pad=0.3))
    rel((12, seg[1]), (12, 49.2), "1 ◆— *", head="-")
    rel((39.5, sam[1]), (39.5, 40.2), "creates", style="--")
    rel((88.5, ol[1]), (88.5, 30.2), "1 ◆— 1", head="-")
    rel((78, 60), (76.2, 60), "uses")
    ys = src[1] + src[3] / 2
    ax.plot([21, 25.5, 25.5, 24], [ys, ys, 60, 60], color=EDGE, lw=0.9)
    ax.text(21.5, ys + 1, "1 — 1 (ds)", fontsize=6.5)
    rel((52, 21), (84, ol[1] - 0.3), "run_stream() calls process()", style="--")
    legend(ax, [("data", "data classes"), ("frozen", "frozen SAM wrapper"), ("learn", "learner classes"),
                ("eval", "evaluation"), ("io", "module functions"), ("line", "composition / association"),
                ("line-dashed", "dependency (creates / calls)")], loc="lower right")
    return save(fig, "fig4_class.png", "Figure 4. Class diagram (main classes in src/clinsam/)")


# ----------------------------------------------------------------------------- DFD


def dfd():
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(15, 6.6))
    for ax in (a0, a1):
        ax.set_xlim(0, 100); ax.set_ylim(0, 80); ax.set_aspect("equal"); ax.axis("off")

    def proc(ax, x, y, r, t):
        ax.add_patch(plt.Circle((x, y), r, fc=C["learn"], ec=EDGE))
        ax.text(x, y, t, ha="center", va="center", fontsize=7.3)

    def store(ax, x, y, w, t):
        ax.plot([x + w, x, x, x + w], [y + 4, y + 4, y, y], color=EDGE, lw=1.1)
        ax.text(x + 1, y + 2, t, va="center", fontsize=7)

    a0.set_title("Level 0 (context diagram)", fontsize=9)
    proc(a0, 50, 40, 13, "0\nClinSAM-Loop")
    box(a0, 1, 62, 26, 9, "Dataset hosts\n(Simula, PraNet, ISIC)", "actor", fs=7.3)
    box(a0, 1, 8, 26, 9, "Correction source\n(ground truth)", "actor", fs=7.3)
    box(a0, 73, 62, 26, 9, "Researcher", "actor", fs=7.3)
    box(a0, 73, 8, 26, 9, "Panel / demo user", "actor", fs=7.3)
    arrow(a0, (20, 61.7), (41, 50), "images + masks", fs=6.5)
    arrow(a0, (20, 17.3), (41, 30), "corrections", fs=6.5)
    arrow(a0, (78, 61.7), (58, 51), "configs, commands", fs=6.5, lpos=0.35)
    arrow(a0, (62, 46), (86, 61.7), "results", fs=6.5, lpos=0.7)
    arrow(a0, (59, 30), (80, 17.3), "outlines, metrics", fs=6.5)

    a1.set_title("Level 1", fontsize=9)
    box(a1, 1, 70, 22, 7, "Dataset hosts", "actor", fs=7.3)
    proc(a1, 12, 52, 7, "1.0\nPrepare\ndata")
    proc(a1, 38, 52, 7, "2.0\nRun\nfrozen SAM")
    proc(a1, 69, 34, 8, "3.0\nOnline\nlearn + fuse")
    proc(a1, 38, 14, 7, "4.0\nScore\n(metrics)")
    proc(a1, 90, 18, 7, "5.0\nReport /\ndemo")
    store(a1, 1, 28, 25, "D1 prepared data")
    store(a1, 52, 58, 32, "D2 SAM logits cache")
    store(a1, 80, 44, 19, "D4 U-Net ckpts")
    store(a1, 50, 2, 30, "D3 results/ (CSV, JSON, PNG)")
    arrow(a1, (12, 69.7), (12, 59.3), "raw zips", fs=6)
    arrow(a1, (12, 44.7), (12, 32.3), "images, 0/1 masks", fs=6, loff=(0, 0))
    arrow(a1, (19.3, 52), (30.7, 52), "image + boxes", fs=6)
    arrow(a1, (45, 54), (51.7, 59.5), "logits", fs=6, loff=(-3, 1))
    arrow(a1, (69, 57.7), (69, 42.3), "logit crops", fs=6)
    arrow(a1, (26.3, 30), (60.7, 33), "image, correction", fs=6)
    arrow(a1, (75.5, 39), (84, 43.7), "weights", fs=6, loff=(-2, 1))
    arrow(a1, (63, 28.5), (44.5, 17), "fused mask", fs=6)
    arrow(a1, (14, 27.7), (31.5, 12.5), "ground truth", fs=6)
    arrow(a1, (44.5, 11), (52, 6.3), "scores", fs=6, loff=(-3, 0))
    arrow(a1, (80.3, 4), (86, 11.5), "tables, plots", fs=6, loff=(4, -1))
    arrow(a1, (90, 43.7), (90, 25.3), "checkpoint", fs=6, loff=(4, 0))
    legend(a1, [("learn", "process"), ("actor", "external entity"), ("line", "data flow")])
    a1.text(1, 2, "data store = open rectangle (D1–D4)", fontsize=6.8, style="italic")
    fig.suptitle("Figure 5. Data flow diagram (Level 0 and Level 1)", fontsize=11, fontweight="bold")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig5_dfd.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    return OUT / "fig5_dfd.png"


# ----------------------------------------------------------------------------- component


def component():
    fig, ax = canvas(12, ymax=75)

    def comp(x, y, w, h, t, kind):
        b = box(ax, x, y, w, h, t, kind, fs=7.5)
        ax.add_patch(plt.Rectangle((x + w - 3.2, y + h - 2.6), 2.4, 1.8, fc="white", ec=EDGE, lw=0.7))
        return b

    cli = comp(2, 64, 30, 8, "Entry points (scripts/)\nprepare_data · cache_sam · run_baseline · run_stream", "io")
    nb = comp(36, 64, 28, 8, "Colab notebook\nnotebooks/colab_run.ipynb", "io")
    ui = comp(68, 64, 30, 8, "Demo (app/demo.py)\nGradio UI", "io")
    lib = FancyBboxPatch((2, 18), 96, 40, boxstyle="round,pad=0.3", fc="#FAFAFA", ec=EDGE, ls="-")
    ax.add_patch(lib)
    ax.text(3, 55.5, "clinsam package (src/clinsam/)", fontsize=8, fontweight="bold")
    d = comp(4, 42, 20, 9, "data / prepare\ndatasets, masks, boxes", "data")
    s = comp(27, 42, 22, 9, "sam2_wrapper\nfrozen SAM 2 / SAM-H", "frozen")
    c = comp(52, 42, 20, 9, "cache\nlogits .npz", "data")
    m = comp(75, 42, 20, 9, "metrics\nDice, IoU, HD, HD95", "eval")
    u = comp(4, 22, 20, 10, "unet\nU-Net (17.3M)", "learn")
    a = comp(27, 22, 22, 10, "auxol\nOnlineLearner, losses,\nfusion, α", "learn")
    st = comp(52, 22, 20, 10, "stream / baseline\nprequential runner", "eval")
    pc = comp(75, 22, 20, 10, "plots / carbon\nfigures, CodeCarbon", "eval")
    ext1 = comp(2, 3, 30, 9, "External libs: PyTorch, sam2,\nsegment_anything, NumPy, SciPy, OpenCV", "infra")
    ext2 = comp(36, 3, 28, 9, "Model weights: HF Hub (SAM 2.1),\nMeta CDN (SAM-H)", "infra")
    ext3 = comp(68, 3, 30, 9, "Google Drive: data, cache,\ncheckpoints, results", "infra")
    for p, q in [((17, 64), (14, 51.3)), ((17, 64), (38, 51.3)), ((35.7, 68), (32.3, 68)),
                 ((24.3, 46), (26.7, 46)), ((49.3, 46), (51.7, 46)), ((62, 41.7), (62, 32.3)), ((51.7, 27), (49.3, 27)),
                 ((26.7, 27), (24.3, 27)), ((72.3, 27), (74.7, 27)), ((72.3, 30), (80, 41.7))]:
        arrow(ax, p, q)
    arrow(ax, (83, 64), (85, 51.3), "also uses sam2_wrapper, auxol", fs=6.5, loff=(3, 0))
    arrow(ax, (17, 64), (55, 32.3), "run_stream", fs=6.5, lpos=0.75)
    for p, q in [((17, 17.7), (17, 12.3)), ((50, 17.7), (50, 12.3)), ((83, 17.7), (83, 12.3))]:
        arrow(ax, p, q, dashed=True)
    legend(ax, [("io", "user-facing component"), ("data", "data component"), ("frozen", "frozen model component"),
                ("learn", "learning component"), ("eval", "evaluation component"), ("infra", "external dependency"),
                ("line", "uses (calls)"), ("line-dashed", "depends on")], loc="upper right", ncol=4)
    return save(fig, "fig6_component.png", "Figure 6. Component diagram")


# ----------------------------------------------------------------------------- sequence


def sequence():
    fig, ax = canvas(12.5, ymax=88)
    parts = ["run_stream()", "SegDataset", "cache\n(load_entry)", "OnlineLearner", "UNet + AdamW", "metrics"]
    xs = [8, 24, 40, 58, 76, 92]
    top = 80
    for x, p in zip(xs, parts):
        box(ax, x - 7, top, 14, 5, p, "infra", fs=7.5)
        ax.plot([x, x], [top - 0.3, 3], color="#808080", ls=":", lw=0.9)
    msgs = [
        (0, 1, "load(i)", 76, False), (1, 0, "image, ground-truth mask", 73, True),
        (0, 2, "load_entry(name)", 70, False), (2, 0, "boxes, SAM logit crops, SAM mask", 67, True),
        (0, 3, "process(image, entry, gt, learn=True)", 64, False),
        (3, 3, "make_input(), make_target()", 60, False),
        (3, 4, "forward(batch of ≤ 32 crops incl. this one)", 56, False), (4, 3, "logits", 53, True),
        (3, 3, "keep u = output of this crop (before the step)", 50, False),
        (3, 4, "loss.backward(); opt.step()", 46, False),
        (3, 3, "best α for this box (grid search vs correction)", 42, False),
        (3, 3, "fuse with α = mean of PREVIOUS 5 best α", 38, False),
        (3, 0, "fused mask, U-Net mask, α used", 34, True),
        (0, 5, "all_metrics(SAM, SAM-in-boxes, ours vs GT)", 30, False), (5, 0, "Dice, IoU, HD, HD95", 27, True),
        (0, 0, "append row; every 100 images print running Dice", 23, False),
    ]
    for a, b, t, y, ret in msgs:
        if a == b:
            ax.annotate("", xy=(xs[a] + 0.3, y - 2), xytext=(xs[a] + 0.3, y),
                        arrowprops=dict(arrowstyle="-|>", connectionstyle="bar,fraction=-0.6", color=EDGE, lw=0.9))
            ax.text(xs[a] + 3.5, y - 1, t, fontsize=6.8, va="center")
        else:
            arrow(ax, (xs[a], y), (xs[b], y), t, dashed=ret, fs=6.8, loff=(0, 0.3))
    ax.add_patch(plt.Rectangle((50, 35.2), 42, 27.8, fill=False, ec="#7F7F7F", ls="-", lw=0.8))
    ax.text(50.5, 61.5, "loop [each box]", fontsize=6.8, fontweight="bold")
    ax.add_patch(plt.Rectangle((1.5, 20.5), 95, 58, fill=False, ec="#7F7F7F", lw=0.8))
    ax.text(95.5, 77, "loop [each image in the stream order]", fontsize=6.8, fontweight="bold", ha="right")
    ax.text(4, 13, "After the stream: evaluate_frozen() repeats load → process(learn=False) → metrics on the external dataset,\n"
            "with no U-Net update and α fixed. Then summarise_run() and the plots write results/stream/…",
            fontsize=7.2, bbox=dict(fc="white", ec="#BFBFBF"))
    legend(ax, [("infra", "participant (function / class)"), ("line", "call"), ("line-dashed", "return")],
           loc="lower right")
    return save(fig, "fig7_sequence.png", "Figure 7. Sequence diagram: one image in the prequential stream")


# ----------------------------------------------------------------------------- deployment


def deployment():
    fig, ax = canvas(12, ymax=72)

    def node(x, y, w, h, t):
        ax.add_patch(plt.Polygon([(x, y + h), (x + 2, y + h + 2), (x + w + 2, y + h + 2), (x + w, y + h)], fc="#BDD7EE", ec=EDGE))
        ax.add_patch(plt.Polygon([(x + w, y), (x + w + 2, y + 2), (x + w + 2, y + h + 2), (x + w, y + h)], fc="#9DC3E6", ec=EDGE))
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=C["infra"], ec=EDGE))
        ax.text(x + 1, y + h - 2, t, fontsize=8, fontweight="bold", va="top")
        return (x, y, w, h)

    lap = node(2, 40, 26, 22, "«device» Student laptop\n(Windows, CPU)")
    box(ax, 4, 42, 22, 9, "git repo, pytest (CPU tests,\nmocked SAM), document\ngenerators", "io", fs=7)
    gh = node(36, 58, 24, 11, "«service» GitHub\nutkarshmallik/ClinSAM-Loop")
    col = node(36, 14, 32, 36, "«VM» Google Colab\nTesla T4 GPU (15 GB)")
    box(ax, 38, 34, 28, 6, "colab_run.ipynb → scripts/*.py", "io", fs=7)
    box(ax, 38, 26, 13, 6, "SAM 2.1-small /\nSAM-H (frozen)", "frozen", fs=6.8)
    box(ax, 53, 26, 13, 6, "U-Net online\nlearner", "learn", fs=6.8)
    box(ax, 38, 17, 28, 6, "Gradio demo (app/demo.py)", "io", fs=7)
    drv = node(76, 20, 22, 26, "«storage» Google Drive\nMyDrive/clinsam/")
    box(ax, 78, 22, 18, 13, "raw/ · data/ · cache/\nweights/ · checkpoints/\nresults/", "data", fs=7)
    hf = node(76, 58, 22, 10, "«service» Model hosts\nHugging Face, Meta CDN")
    dh = node(2, 10, 26, 13, "«service» Dataset hosts\nSimula, Google Drive\n(PraNet), ISIC S3")
    br = node(76, 2, 22, 9, "«device» Browser\n(panel, guide)")
    arrow(ax, (28, 56), (35.7, 62), "git push", fs=6.5)
    arrow(ax, (48, 57.7), (48, 50.3), "git clone / pull", fs=6.5)
    arrow(ax, (75.7, 62), (68.3, 48), "weights (HTTPS)", fs=6.5)
    arrow(ax, (28.3, 17), (35.7, 22), "datasets (HTTPS)", fs=6.5)
    arrow(ax, (68.3, 33), (75.7, 33), "mount (FUSE)", fs=6.5)
    arrow(ax, (75.7, 26), (68.3, 26), "", fs=6.5)
    arrow(ax, (52, 13.7), (75.7, 7), "Gradio share link (HTTPS)", fs=6.5)
    ax.text(2, 31, "Manual step: results/ on Drive → results.zip\n→ downloaded and copied into the repo's results/,\nthen committed from the laptop.",
            fontsize=6.8, style="italic", va="center", bbox=dict(fc="white", ec="#BFBFBF", ls="--"))
    legend(ax, [("infra", "node (device / VM / service)"), ("io", "deployed artefact"), ("frozen", "frozen model"),
                ("learn", "trained model"), ("data", "stored data"), ("line", "network connection")],
           loc="upper left", ncol=1)
    return save(fig, "fig8_deployment.png", "Figure 8. Deployment diagram")


if __name__ == "__main__":
    for f in (hld, lld, usecase, classes, dfd, component, sequence, deployment):
        print("wrote", f().name)
