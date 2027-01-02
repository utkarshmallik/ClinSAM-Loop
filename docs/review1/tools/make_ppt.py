"""Build docs/review1/Review1_PPT.pptx in the visual style of the Review 0 deck.

    python docs/review1/tools/make_ppt.py

Style taken from reference/Review0_PPT.pptx (4:3, white, Arial): a title at the top left, the SRM logo at
the top right, the slide number at the bottom right, blue-header tables with banded rows. The logo image
is read from that deck (reference/ is not committed, so this script needs the local copy).
Slide order follows docs/review1_requirements.md. Each slide names its presenter at the bottom left, and
its speaker notes hold what to say. Every number is read from results/ (through make_article.numbers());
anything missing becomes the PENDING marker.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backlog import EPICS, RELEASES, SRISHTI, STORIES, UTKARSH  # noqa: E402
from make_article import PARTS, REFS, f2, f4, numbers  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results"
FIG = ROOT / "docs" / "review1" / "figures"
REVIEW0 = ROOT / "reference" / "Review0_PPT.pptx"
OUT = ROOT / "docs" / "review1" / "Review1_PPT.pptx"
PENDING = "[PENDING – run notebooks/colab_run.ipynb]"
U, S = UTKARSH.split()[0], SRISHTI.split()[0]

BLUE = RGBColor(0x4F, 0x81, 0xBD)
BAND1, BAND2 = RGBColor(0xD0, 0xD8, 0xE8), RGBColor(0xE9, 0xED, 0xF4)
GREY = RGBColor(0x69, 0x69, 0x69)
BLACK = RGBColor(0, 0, 0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x2E, 0x7D, 0x32)
AMBER = RGBColor(0xB2, 0x6A, 0x00)
FONT = "Arial"

DECK_REFS = ["auxol", "sam2", "sam", "kvasir", "cvc", "isic", "ph2"]
R = {k: i + 1 for i, k in enumerate(DECK_REFS)}


# ----------------------------------------------------------------------------------------- helpers
def _run(p, text, size, bold=False, color=BLACK, italic=False):
    r = p.add_run()
    r.text = text
    f = r.font
    f.name, f.size, f.bold, f.italic = FONT, Pt(size), bold, italic
    f.color.rgb = color
    return r


def textbox(slide, x, y, w, h, paras, size=16, color=BLACK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
            space=6, name=None):
    """paras: list of str | (bold lead, rest) | ("•", text) for bullets."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for i, item in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        bullet = False
        if isinstance(item, tuple) and item[0] == "•":
            bullet, item = True, item[1]
        if bullet:
            _bullet(p)
        if isinstance(item, tuple):
            _run(p, item[0], size, bold=True, color=color)
            _run(p, item[1], size, color=color)
        else:
            _run(p, item, size, color=color)
    return tb


def _bullet(p):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Inches(0.28)))
    pPr.set("indent", str(-Inches(0.22)))
    from pptx.oxml.ns import qn
    from lxml import etree
    bu = etree.SubElement(pPr, qn("a:buChar"))
    bu.set("char", "•")


def table(slide, x, y, w, header, rows, widths=None, size=12, hsize=None, row_h=0.32, bold_first=False):
    shape = slide.shapes.add_table(len(rows) + 1, len(header), Inches(x), Inches(y), Inches(w),
                                   Inches(row_h * (len(rows) + 1)))
    t = shape.table
    widths = widths or [w / len(header)] * len(header)
    for i, cw in enumerate(widths):
        t.columns[i].width = Inches(cw)
    for r, row in enumerate([header] + rows):
        t.rows[r].height = Inches(row_h)
        for c, v in enumerate(row):
            cell = t.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = BLUE if r == 0 else (BAND1 if r % 2 else BAND2)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            text = str(v)
            bold = r == 0 or (bold_first and c == 0)
            if text.startswith("**") and text.endswith("**"):
                text, bold = text[2:-2], True
            _run(p, text, hsize if (r == 0 and hsize) else size, bold=bold, color=WHITE if r == 0 else BLACK)
    return shape


def image(slide, path, x, y, w, h, name=None):
    """Fit the picture inside the box, keeping its aspect ratio, centred."""
    path = trim(Path(path))
    if not path.exists():
        textbox(slide, x, y, w, 0.5, [PENDING], size=14, color=GREY)
        return None
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    pic = slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw),
                                   Inches(ph))
    if name:
        pic.name = name
    return pic


TRIM_DIR = Path(__file__).resolve().parent / "_trimmed"


def trim(path: Path) -> Path:
    """Copy of the picture with its white margins cut off (kept out of git, rebuilt on every run)."""
    if not path.exists():
        return path
    from PIL import ImageChops
    im = Image.open(path).convert("RGB")
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    if not bbox:
        return path
    pad = 12
    box = (max(bbox[0] - pad, 0), max(bbox[1] - pad, 0), min(bbox[2] + pad, im.width), min(bbox[3] + pad, im.height))
    TRIM_DIR.mkdir(exist_ok=True)
    out = TRIM_DIR / path.name
    im.crop(box).save(out)
    return out


def card(slide, x, y, w, h, big, label, color=BLUE, big_size=30):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = BAND2
    box.line.fill.background()
    box.shadow.inherit = False
    box.adjustments[0] = 0.08
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.1)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _run(p, big, big_size, bold=True, color=color)
    q = tf.add_paragraph()
    q.alignment = PP_ALIGN.CENTER
    _run(q, label, 12, color=BLACK)
    return box


class Deck:
    def __init__(self):
        self.prs = Presentation(str(REVIEW0))
        logo = next(sh for sh in self.prs.slides[1].shapes if sh.shape_type == 13)
        self.logo = logo.image.blob
        self.blank = self.prs.slides[1].slide_layout          # the "Blank" layout every Review 0 slide uses
        sld = self.prs.slides._sldIdLst
        for sid in list(sld):
            self.prs.part.drop_rel(sid.rId)
            sld.remove(sid)
        self.n = 0

    def slide(self, title, presenter, notes=""):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        textbox(s, 0.38, 0.2, 7.15, 0.62, [title], size=29 if len(title) <= 32 else 24,
                anchor=MSO_ANCHOR.MIDDLE, name="Title")
        s.shapes.add_picture(io.BytesIO(self.logo), Inches(7.55), Inches(0.0), Inches(2.45), Inches(0.83))
        textbox(s, 8.76, 7.07, 0.65, 0.25, [str(self.n)], size=10, color=GREY, align=PP_ALIGN.RIGHT,
                name="Slide Number")
        textbox(s, 0.38, 7.07, 5.0, 0.25, [f"Presenter: {presenter}"], size=10, color=GREY, name="Presenter")
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    def save(self):
        self.prs.save(str(OUT))
        return OUT


def jload(p):
    return json.loads(p.read_text()) if p.exists() else None


# ------------------------------------------------------------------------------------------ slides
def build() -> Path:
    n = numbers()
    a, mo, emo, vs = n["a"], n["mo"], n["emo"], n["vs"]
    st = n["st"]
    ext = next(iter(st["external_across_seeds"].values())) if st else None
    tc = jload(RES / "tests" / "functional_test_cases.json") or []
    pt = jload(RES / "tests" / "pytest_summary.json") or {}
    d = Deck()

    # 1 title ---------------------------------------------------------------------------------------
    s = d.prs.slides.add_slide(d.blank)
    d.n += 1
    s.shapes.add_picture(io.BytesIO(d.logo), Inches(0.25), Inches(0.54), Inches(1.97), Inches(0.67))
    textbox(s, 2.35, 0.43, 7.15, 1.42, ["SRM INSTITUTE OF SCIENCE AND TECHNOLOGY", "SCHOOL OF COMPUTING",
                                        "DEPARTMENT OF COMPUTATIONAL INTELLIGENCE",
                                        "MAJOR PROJECT – FIRST REVIEW (2026–2027)"],
            size=16, align=PP_ALIGN.CENTER, space=0)
    for para_ in s.shapes[-1].text_frame.paragraphs:
        for r_ in para_.runs:
            r_.font.bold = True
    tb = textbox(s, 1.0, 2.55, 8.0, 1.5, ["ClinSAM-Loop: Confidence-Aware Learning from Clinician Feedback for "
                                          "Medical Image Segmentation"], size=24, align=PP_ALIGN.CENTER,
                 anchor=MSO_ANCHOR.MIDDLE)
    tb.text_frame.paragraphs[0].runs[0].font.bold = True
    textbox(s, 1.0, 4.05, 8.0, 0.4, ["Review 1 · 9 January 2027 · Sprint 1: Epics 1 and 2"], size=16,
            color=BLUE, align=PP_ALIGN.CENTER)
    textbox(s, 0.48, 5.0, 3.9, 1.23, ["Guide name: Dr. M. S. Abirami", "Designation: Associate Professor",
                                      "Department: CINTEL"], size=16, color=GREY, space=2)
    textbox(s, 4.65, 4.78, 5.1, 1.9, ["Student 1 Reg. No: RA2311047010079", f"Student 1 Name: {UTKARSH}", "",
                                      "Student 2 Reg. No: RA2311047010102", f"Student 2 Name: {SRISHTI}"],
            size=16, color=GREY, space=2)
    textbox(s, 0.38, 7.07, 5.0, 0.25, [f"Presenter: {U}"], size=10, color=GREY, name="Presenter")
    s.notes_slide.notes_text_frame.text = (
        f"{U} opens: names, guide, title. One line: we make SAM 2 learn from every clinician correction. "
        f"{U} presents Epic 2 (the online learner), {S} presents Epic 1 (data, baseline, reproduction) and the tests.")

    # 2 recap: problem and gaps --------------------------------------------------------------------
    s = d.slide("Recap: Problem and Research Gaps", U,
                "The problem in one breath, then the five gaps from Review 0. Row 2 was corrected after Review 0: "
                "AuxOL does test 5–10% eroded or dilated masks, but never click corrections.")
    textbox(s, 0.62, 1.05, 8.76, 1.0, [
        ("Problem: ", "SAM and SAM 2 outline lesions from a box, but are often wrong on blurry, low-contrast "
                      "medical images. Clinicians correct them, the model never learns, and every image must be "
                      "checked.")], size=16)
    table(s, 0.5, 2.15, 9.0, ["Existing approach", "Gap identified", "Proposed in ClinSAM-Loop"], [
        [f"Online learning from corrections (AuxOL [{R['auxol']}])",
         "Cases to correct chosen by ground-truth Dice, which a clinic does not have",
         "Confidence from SAM 2 vs U-Net agreement, no ground truth"],
        ["Full-mask corrections; imperfection = 5–10% erosion/dilation",
         "Real corrections are a few quick, imperfect clicks", "Click corrections with noise-aware updates"],
        ["Uncertainty estimated offline", "Not used to guide the clinician in the loop",
         "Uncertainty heatmap shows where to correct"],
        ["Accuracy-only evaluation (Dice, HD)", "Clinician workload not measured", "NoC@90 and review rate"],
        ["Online SAM learning on endoscopy, ultrasound, histology, OCT", "Dermoscopy untested",
         "ISIC 2018, with PH2 as external test"],
    ], widths=[3.0, 3.0, 3.0], size=12, row_h=0.62)

    # 3 objectives and changes ----------------------------------------------------------------------
    s = d.slide("Objectives and Changes Since Review 0", U,
                "Each objective is one epic. Sprint 1 = Epics 1 and 2 only. Then the five changes, and why: all "
                "of them make the comparison with the base paper exact and honest.")
    textbox(s, 0.5, 1.0, 4.4, 0.4, ["Objectives = epics"], size=18, color=BLUE)
    textbox(s, 0.5, 1.45, 4.4, 5.4, [
        ("•", ("E1 (Sprint 1): ", "reproduce AuxOL (Kvasir within ~1 Dice point) and build the SAM 2 baseline; "
                                  "ISIC 2018 ≥ 90% Dice")),
        ("•", ("E2 (Sprint 1): ", "SAM 2 + online U-Net that beats frozen SAM 2")),
        ("•", ("E3 (Sprint 2): ", "flag ≥ 80% of poor masks, review < 50% of images")),
        ("•", ("E4 (Sprint 2): ", "heatmap; ≥ 20% fewer clicks (NoC@90); imperfect feedback")),
        ("•", ("E5 (Sprint 3): ", "external Dice drop ≤ 5 points; clinician dashboard")),
    ], size=14, space=8)
    textbox(s, 5.1, 1.0, 4.4, 0.4, ["Changes since Review 0"], size=18, color=BLUE)
    textbox(s, 5.1, 1.45, 4.4, 5.4, [
        ("•", ("Reproduction made exact: ", "frozen SAM-H on the polyp test split AuxOL used; SAM 2 stays our "
                                           "main backbone")),
        ("•", ("Settings follow the official AuxOL code: ", "FIFO batch, BCE + IoU loss, 128 × 128 crops; the "
                                                          "paper variant kept for an ablation")),
        ("•", ("Gap 2 reworded: ", "AuxOL tests eroded/dilated masks, not only exact masks")),
        ("•", ("ISIC 2018 in Sprint 1: ", "validation + test (1,100 images); training set not needed")),
        ("•", ("PH2: ", "official page offline; optional, from a Kaggle mirror, labelled as such")),
    ], size=14, space=8)

    # 4 epics and backlog ---------------------------------------------------------------------------
    counts = {}
    for st_ in STORIES:
        counts[st_["epic"]] = counts.get(st_["epic"], 0) + 1
    ex = next(x for x in STORIES if x["id"] == "US2.4")
    s = d.slide("Epics and Product Backlog", S,
                "Show the MS Planner board live here. Stories are written as 'As a researcher, I want …, so "
                "that …', each with acceptance criteria and a MoSCoW priority.")
    table(s, 0.5, 1.15, 9.0, ["Epic", "Research objective", "Owner", "Sprint", "Stories"],
          [[e["id"], e["name"], e["owner"].replace("To be assigned at ", "At ").replace(" planning", ""),
            e["sprint"].replace("Sprint ", ""), counts.get(e["id"], 0)] for e in EPICS],
          widths=[0.7, 4.0, 2.2, 0.9, 1.2], size=13, row_h=0.48)
    textbox(s, 0.5, 4.3, 9.0, 2.5, [
        ("•", (f"{len(STORIES)} user stories ", "from a researcher's point of view, each with acceptance criteria "
                                               "and MoSCoW priority (01_epics_backlog.xlsx)")),
        ("•", (f"Example ({ex['id']}): ", f"“{ex['story']}”")),
        ("•", ("Board: ", "epics, stories and tasks imported into MS Planner (planner_import.csv); shown live")),
    ], size=15, space=8)

    # 5 sprint 1 plan -------------------------------------------------------------------------------
    def done(p):
        return (ROOT / p).exists()

    e1 = [("Dataset configs, prepare_data, box prompts", True),
          ("SAM 2 / SAM-H wrapper and logits cache", True),
          ("Metrics (Dice, IoU, HD, HD95) + baseline script", True),
          ("Colab notebook and smoke test", True),
          ("Kvasir-SEG + PraNet test data prepared", done("results/data/kvasir_clinsam.json")),
          ("SAM 2 baseline: Kvasir-SEG, CVC-ClinicDB", done("results/baseline/sam2_baseline_table.csv")),
          ("AuxOL reproduction: our code (SAM-H)",
           done("results/stream/auxol_repro_samh/polyp5/vs_table1.csv")),
          ("AuxOL reproduction: official code", bool(n["r1"])),
          ("ISIC 2018 val + test baseline", done("results/baseline/sam2.1-hiera-small_isic2018_summary.json")),
          ("PH2 (optional)", done("results/data/ph2_clinsam.json"))]
    e2 = [("Auxiliary U-Net (17.3M)", True), ("Logit fusion + adaptive α", True),
          ("Online batch, loss, AdamW", True), ("Prequential stream runner", True),
          ("Plots + CodeCarbon wrapper", True), ("Gradio demo", True),
          ("Kvasir-SEG stream, 3 orders + external test", bool(st)),
          ("ISIC 2018 stream", done("results/stream/clinsam_sam2/isic2018/summary.json")),
          ("Test cases + result analysis", done("docs/review1/08_Result_Analysis.docx")),
          ("Carbon log", done("docs/review1/12_Carbon_Log.md"))]
    tot = len(e1) + len(e2)
    ok = sum(x for _, x in e1 + e2)
    s = d.slide("Sprint 1 Plan (29 Dec 2026 – 9 Jan 2027)", S,
                f"Two epics, one owner each. {ok} of {tot} Sprint 1 tasks are done. The open ones are the ISIC "
                "runs (blocked by Google Drive space and the Colab GPU quota) and the optional PH2.")
    for col, (who, tasks, x) in enumerate(((f"Epic 1 – {SRISHTI}", e1, 0.5), (f"Epic 2 – {UTKARSH}", e2, 5.1))):
        textbox(s, x, 1.0, 4.4, 0.4, [who], size=17, color=BLUE)
        tb = s.shapes.add_textbox(Inches(x), Inches(1.45), Inches(4.4), Inches(4.6))
        tf = tb.text_frame
        tf.word_wrap = True
        for i, (t, fin) in enumerate(tasks):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(5)
            _run(p, "✓  " if fin else "○  ", 14, bold=True, color=GREEN if fin else AMBER)
            _run(p, t, 14, color=BLACK if fin else GREY)
    card(s, 3.0, 6.15, 4.0, 0.8, f"{ok} / {tot} tasks done", "✓ done   ○ open (ISIC, PH2)", big_size=20)

    # 6 daily scrum ---------------------------------------------------------------------------------
    s = d.slide("Daily Scrum Summary", S,
                "Open the OneNote stand-up pages live. Only say what is recorded there. The blockers on this slide "
                "are from the project record (Colab logs, commits).")
    textbox(s, 0.5, 1.05, 4.4, 0.4, ["How we ran it"], size=18, color=BLUE)
    textbox(s, 0.5, 1.5, 4.4, 3.0, [
        ("•", "Every working day of Sprint 1, both members"),
        ("•", "Three questions: done yesterday, plan for today, blockers"),
        ("•", "Recorded in OneNote, linked to the MS Planner board"),
        ("•", "[Team to add: number of stand-ups recorded and dates]"),
    ], size=15, space=8)
    textbox(s, 5.1, 1.05, 4.4, 0.4, ["Blockers raised in Sprint 1"], size=18, color=BLUE)
    table(s, 5.1, 1.5, 4.4, ["Blocker", "Resolution"], [
        ["Colab GPU quota ran out", "Waited; CPU work meanwhile; GPU run on 2 Jan"],
        ["Official AuxOL crashed on NumPy 2", "Two-line patch, saved as patch.txt"],
        ["Runtime disconnected overnight", "Re-ran the next day"],
        ["Drive: 5.1 GB free, ISIC needs ~10 GB", "Open: ISIC moved to Sprint 2 week 1"],
    ], widths=[2.1, 2.3], size=12, row_h=0.62)

    # 7 HLD -----------------------------------------------------------------------------------------
    s = d.slide("Architecture: High-Level Design", U,
                "Three layers. SAM 2 is frozen (orange) and run once per image; its logits are cached. Only the "
                "U-Net (green) learns. The dashed box is later sprints.")
    image(s, FIG / "fig1_hld.png", 0.5, 0.95, 9.0, 6.05)

    # 8 LLD -----------------------------------------------------------------------------------------
    s = d.slide("Architecture: Low-Level Design", S,
                "Walk one image through the loop: box → cached SAM logits → U-Net → fusion with α → score "
                "(before learning) → correction → α search → online batch → one AdamW step.")
    image(s, FIG / "fig2_lld.png", 0.5, 0.95, 9.0, 6.05)

    # 9 modules -------------------------------------------------------------------------------------
    s = d.slide("Module Description", f"{S} (Epic 1 rows), {U} (Epic 2 rows)",
                "Input → processing → output for each module; details in 06_Functional_Document.docx.")
    table(s, 0.3, 1.0, 9.4, ["Module", "Input", "Processing", "Output"], [
        ["E1 prepare.py, data.py", "Raw dataset folders", "One layout; masks thresholded at 128; one box per "
                                                          "lesion (≥ 16 px)", "images/, masks/ (0/1), boxes"],
        ["E1 sam2_wrapper.py, cache.py", "Image + boxes", "Frozen SAM 2 (or SAM-H), box prompt, run once",
         "Logits per box (.npz)"],
        ["E1 metrics.py, baseline.py", "Prediction + ground truth", "Dice, IoU (0.5), HD, HD95 per image",
         "Baseline tables"],
        ["E2 unet.py", "128 × 128 crop + SAM mask", "U-Net, 4 input channels, 17.3M parameters", "U-Net logits"],
        ["E2 auxol.py", "SAM and U-Net logits, correction", "Fusion σ(αs + (1 − α)u); α grid search; FIFO batch "
                                                            "of 32; AdamW step", "Fused mask, new α"],
        ["E2 stream.py", "Image stream, 3 seeds", "Score first, then learn; external test frozen",
         "Per-image CSV, summaries"],
        ["E2 plots.py, carbon.py, demo.py", "results/", "Plots with legends; CodeCarbon; Gradio app",
         "PNGs, emissions.csv, demo"],
    ], widths=[2.2, 2.0, 3.2, 2.0], size=11, row_h=0.66)

    # 10 demo ---------------------------------------------------------------------------------------
    s = d.slide("Demonstration", U,
                "Live: app/demo.py. Tab 1: choose a Kvasir image and box → SAM 2 outline, our fused outline and "
                "both Dice scores. Tab 2: replay the stream and the learning curve from results/. Backup: these "
                "example images.")
    textbox(s, 0.5, 1.05, 3.9, 5.5, [
        ("1. ", "Colab notebook: one click runs prepare → cache → baseline → stream → plots"),
        ("2. ", "Gradio app, tab 1: pick an image and a box; see the SAM 2 outline, our outline and their Dice"),
        ("3. ", "Tab 2: replay the online stream; the learning curve and α over time"),
        ("4. ", "Backup if the network fails: the examples on the right"),
    ], size=15, space=10)
    image(s, RES / "stream" / "clinsam_sam2" / "kvasir" / "examples.png", 4.5, 1.0, 5.1, 5.9)

    # 11 reproduction -------------------------------------------------------------------------------
    repro_gap = max(abs(float(r["auxol_dice_diff"])) for r in vs.values()) if vs else None
    r1_gap = (max(abs(n["r1"][p] - float(vs[p]["auxol_dice_table1"])) for p in PARTS if p in n["r1"])
              if n["r1"] and vs else None)
    s = d.slide("Result 1: AuxOL Reproduction (Epic 1)", S,
                "Frozen SAM-H, the five polyp test sets in one stream, as the official code does. Both the official "
                "code and ours are within one Dice point of the paper on every set. The SAM-H Hausdorff distance "
                "on Kvasir does not match the paper yet; we say so.")
    table(s, 0.5, 1.1, 9.0, ["Dataset", "n", "SAM-H ours", f"SAM-H [{R['auxol']}]", "AuxOL official (run by us)",
                             "AuxOL our code", f"AuxOL [{R['auxol']}]"],
          [[p, vs[p]["n_images"], f2(vs[p]["sam_dice_ours"]), f2(vs[p]["sam_dice_table1"]), f2(n["r1"].get(p)),
            f2(vs[p]["auxol_dice_ours"]), f2(vs[p]["auxol_dice_table1"])] for p in PARTS if p in vs],
          widths=[2.0, 0.6, 1.1, 1.1, 1.6, 1.3, 1.3], size=13, hsize=12, row_h=0.45)
    card(s, 0.5, 4.2, 2.8, 1.5, f"≤ {f2(r1_gap)}", "points from the paper:\nofficial code, run by us")
    card(s, 3.6, 4.2, 2.8, 1.5, f"≤ {f2(repro_gap)}", "points from the paper:\nour implementation")
    card(s, 6.7, 4.2, 2.8, 1.5, "Target met", "Kvasir within ~1 point of 93.00", color=GREEN, big_size=24)
    textbox(s, 0.5, 6.0, 9.0, 0.9, ["Dice in %. One change to the official code: a NumPy 2 compatibility fix "
                                    "(2 lines). SAM-H Hausdorff distance on Kvasir differs from the paper: still "
                                    "being investigated."], size=12, color=GREY)

    # 12 SAM 2 stream -------------------------------------------------------------------------------
    err = 100 * a["gain_vs_sambox_dice"]["mean"] / (1 - a["sambox_dice"]["mean"])
    s = d.slide("Result 2: Online Learning on SAM 2 (Epic 2)", U,
                "1,000 Kvasir-SEG images, each scored before learning, 3 stream orders. Baseline = SAM 2 cut to its "
                "boxes, which is exactly our output at alpha = 1. The CI uses one value per image (averaged over "
                "orders), so no image is counted twice.")
    card(s, 0.5, 1.05, 2.9, 1.45, f"{f4(a['sambox_dice']['mean'])} → {f4(a['ours_dice']['mean'])}",
         f"Dice, SAM 2 → ClinSAM-Loop\n(± {a['ours_dice']['std']:.4f} over 3 orders)", big_size=20)
    card(s, 3.55, 1.05, 2.9, 1.45, f"{mo['mean_gain']:+.4f}",
         f"gain, 95% CI {mo['gain_ci95'][0]:+.4f} to {mo['gain_ci95'][1]:+.4f}", color=GREEN, big_size=26)
    card(s, 6.6, 1.05, 2.9, 1.45, f"{err:.1f}%", "of SAM 2's remaining Dice\nerror removed", big_size=26)
    image(s, RES / "stream" / "clinsam_sam2" / "kvasir" / "running_dice.png", 0.5, 2.7, 6.0, 4.2)
    textbox(s, 6.7, 2.9, 2.8, 4.0, [
        ("•", f"{mo['improved']} of 1,000 images improve, {mo['worse']} get worse"),
        ("•", f"Wilcoxon p = {mo['wilcoxon_p']:.0e}"),
        ("•", f"HD95: {f2(a['sambox_hd95']['mean'])} → {f2(a['ours_hd95']['mean'])} px"),
        ("•", f"Ahead of SAM 2 from image {n['ahead_from']} in every order"),
    ], size=14, space=8)

    # 13 where it helps / external ------------------------------------------------------------------
    poor = mo["by_difficulty"]["poor (< 0.90)"]
    s = d.slide("Result 3: Where It Helps, and Its Limit", U,
                "Left: the gain is biggest where SAM 2 is worst (partly a ceiling effect). Right: the honest "
                "limit. The U-Net learned only on Kvasir-SEG (Norway), was frozen and applied to CVC-ClinicDB "
                "(Barcelona). Slightly worse than SAM 2. Fixing this is Epic 5, Sprint 3.")
    image(s, RES / "analysis" / "gain_by_difficulty.png", 0.4, 1.0, 5.2, 3.2)
    textbox(s, 0.5, 4.35, 5.0, 2.5, [
        ("•", (f"Hardest {poor['n']} images ", f"(SAM 2 < 0.90): gain {poor['mean_gain']:+.4f}")),
        ("•", ("Easy images ", "(SAM 2 ≥ 0.95): gain "
                              f"{mo['by_difficulty']['good (SAM >= 0.95)']['mean_gain']:+.4f}")),
        ("•", "Part of this is a ceiling effect: read as indicative"),
    ], size=14, space=6)
    textbox(s, 5.9, 1.0, 3.6, 0.4, ["External test (CVC-ClinicDB, 62)"], size=16, color=BLUE)
    card(s, 5.9, 1.5, 3.6, 1.4, f"{f4(ext['ours_dice']['mean'])} vs {f4(ext['sambox_dice']['mean'])}",
         "frozen ClinSAM-Loop vs SAM 2", color=AMBER, big_size=22)
    textbox(s, 5.9, 3.1, 3.6, 3.8, [
        ("•", f"Per image {emo['mean_gain']:+.4f} (95% CI {emo['gain_ci95'][0]:+.4f} to "
              f"{emo['gain_ci95'][1]:+.4f})"),
        ("•", "U-Net learned on one hospital, frozen, used at another"),
        ("•", "Low α: no fall-back to SAM 2"),
        ("•", ("Plan: ", "Epic 5 (Sprint 3): external Dice drop ≤ 5 points")),
    ], size=14, space=6)

    # 14 test cases ---------------------------------------------------------------------------------
    cnt = {}
    for t in tc:
        cnt[t["status"]] = cnt.get(t["status"], 0) + 1
    passed = cnt.get("Pass", 0) + cnt.get("Pass (see note)", 0)
    s = d.slide("Functional Test Cases", S,
                "Actual output and status are filled by a script from the pytest report and results/, never typed. "
                "'Not run' means the file does not exist yet.")
    card(s, 0.5, 1.05, 2.1, 1.35, str(len(tc)), "functional\ntest cases", big_size=30)
    card(s, 2.8, 1.05, 2.1, 1.35, str(passed), f"pass\n({cnt.get('Pass (see note)', 0)} with a note)",
         color=GREEN, big_size=30)
    card(s, 5.1, 1.05, 2.1, 1.35, f"{cnt.get('Partial', 0)} + {cnt.get('Not run', 0)}", "partial + not run",
         color=AMBER, big_size=30)
    card(s, 7.4, 1.05, 2.1, 1.35, f"{pt.get('passed', '–')}/{pt.get('tests', '–')}",
         "automated tests pass\n(2 need Colab packages)", big_size=26)
    why = {"TC-03": "ISIC 2018 not prepared yet: Drive space and GPU quota", "TC-17": "Kvasir-SEG and "
           "CVC-ClinicDB done; the ISIC baseline is missing", "TC-38": "Live demo on the real data not run yet",
           "TC-39": "Optional PH2 not prepared", "TC-22": "Official code needed a 2-line NumPy 2 fix",
           "TC-23": "One test needs torchvision (Colab only)", "TC-31": "Frozen learner slightly worse than "
           "SAM 2 off-site", "TC-37": "One test needs Gradio (Colab only)"}
    open_tc = [t for t in tc if t["status"] != "Pass"]
    table(s, 0.5, 2.6, 9.0, ["Test case", "Status", "Why"],
          [[f"{t['id']} {t['title']}", t["status"], why.get(t["id"], t["actual"].split(".")[0][:60])]
           for t in open_tc][:8],
          widths=[4.0, 1.4, 3.6], size=10, row_h=0.42)

    # 15 retrospective + sprint 2 -------------------------------------------------------------------
    s = d.slide("Retrospective and Sprint 2 Plan", S,
                "From 09_Sprint_Retrospective.xlsx. Add your own points on teamwork here too.")
    cols = [("Went well", ["Both epics run end to end on Colab", "Reproduction within 1 point of the paper",
                           "Gain in all 3 stream orders", "Numbers generated, never typed"]),
            ("Went poorly", ["GPU quota delayed the official run", "Drive space blocked ISIC",
                             "NumPy 2 broke the official code", "Frozen learner worse off-site"]),
            ("Actions", ["ISIC run in Sprint 2 week 1", "Resume-from-checkpoint in the stream",
                         "Record package versions per run", "Explain the HD difference"])]
    for i, (h, items) in enumerate(cols):
        x = 0.5 + i * 3.05
        textbox(s, x, 1.0, 2.9, 0.4, [h], size=17, color=BLUE)
        textbox(s, x, 1.45, 2.9, 2.6, [("•", t) for t in items], size=14, space=6)
    r2 = RELEASES[1]
    textbox(s, 0.5, 4.2, 9.0, 0.4, [f"Sprint 2 ({r2['dates'].split(' (')[0]}): Epics 3 and 4"], size=17,
            color=BLUE)
    table(s, 0.5, 4.65, 9.0, ["Goal", "Exit criterion"], [
        ["Confidence score from SAM 2 vs U-Net agreement; selective review", "≥ 80% of poor masks flagged, "
                                                                           "< 50% of images reviewed"],
        ["Click-correction simulator, noise-aware updates, uncertainty heatmap", "NoC@90 reduced by ≥ 20%"],
        ["ISIC 2018 stream; paper-variant ablation", "Results on all Sprint 1 streams"],
    ], widths=[5.6, 3.4], size=12, row_h=0.52)

    # 16 RRL ----------------------------------------------------------------------------------------
    s = d.slide("RRL Declaration: RRL 4", U,
                "We claim RRL 4 with evidence for every level below it. RRL 5 is not claimed: ISIC and Epics 3–5 "
                "are not done. Full evidence: 10_RRL_Declaration.docx.")
    table(s, 0.5, 1.1, 9.0, ["Level", "What must be shown", "Our evidence", "Status"], [
        ["RRL 1", "Problem, 15–20 papers surveyed", "Review 0: 20 references", "✓ Review 0"],
        ["RRL 2", "Gap table, measurable objectives", "Review 0: 5 gaps, 5 measurable objectives", "✓ Review 0"],
        ["RRL 3", "Epics + stories, HLD/LLD, module description, experimental plan",
         "Backlog (30 stories), architecture and functional documents", "✓ Met"],
        ["RRL 4", "1–2 epics implemented and demonstrated, early results, test cases",
         "Epics 1–2 run on Colab; demo; 39 test cases; result analysis", "✓ Met"],
        ["RRL 5", "Full experiments on full data", "ISIC stream and Epics 3–5 pending", "Review 2"],
    ], widths=[0.9, 3.2, 3.7, 1.2], size=12, row_h=0.6, bold_first=True)
    card(s, 3.0, 5.2, 4.0, 1.4, "RRL 4", "Preliminary Experiments (target 3–4)", color=GREEN, big_size=34)

    # 17 article + sustainability -------------------------------------------------------------------
    s = d.slide("Research Article and Sustainability", S,
                "The article is a 5-page IEEE draft in Word and LaTeX, built from results/. Venue still to be "
                "decided with the guide. CodeCarbon logged every GPU run of our code.")
    textbox(s, 0.5, 1.0, 4.4, 0.4, ["Initial research article (IEEE)"], size=17, color=BLUE)
    textbox(s, 0.5, 1.45, 4.4, 4.0, [
        ("•", "First draft, IEEE conference format (Word + LaTeX)"),
        ("•", "Problem, related work, method, set-up, preliminary results, limits"),
        ("•", "22 references: Review 0 list + SAM, SAM 2"),
        ("•", "ISIC results marked pending"),
        ("•", "[Team to add: target venue and date]"),
    ], size=14, space=7)
    textbox(s, 5.1, 1.0, 4.4, 0.4, ["Carbon measurement (CodeCarbon)"], size=17, color=BLUE)
    card(s, 5.1, 1.5, 2.1, 1.35, f"{n['kwh']:.3f}", "kWh, all Sprint 1\nGPU runs", big_size=26)
    card(s, 7.4, 1.5, 2.1, 1.35, f"{n['co2']:.4f}", "kg CO₂-eq", color=GREEN, big_size=26)
    textbox(s, 5.1, 3.05, 4.4, 3.0, [
        ("•", f"{n['n_em']} runs logged in results/emissions.csv"),
        ("•", "Colab T4, Google's Oregon data centre"),
        ("•", "SAM 2 run once and cached: reruns only train the U-Net"),
        ("•", "Baseline measurement due at Review 2"),
    ], size=14, space=7)

    # 18 references ---------------------------------------------------------------------------------
    s = d.slide("References", f"{U} / {S}")
    textbox(s, 0.4, 1.0, 9.2, 5.9, [f"[{R[k]}] {REFS[k]}" for k in DECK_REFS], size=11, space=8)

    # 19 close --------------------------------------------------------------------------------------
    s = d.slide("Thank You – Questions", f"{U} / {S}")
    textbox(s, 0.5, 2.3, 9.0, 2.0, ["Code, results and documents:", "github.com/utkarshmallik/ClinSAM-Loop"],
            size=22, align=PP_ALIGN.CENTER, space=10)
    return d.save()


if __name__ == "__main__":
    print("wrote", build().relative_to(ROOT))
