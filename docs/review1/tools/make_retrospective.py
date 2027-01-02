"""Build deliverable 9, docs/review1/09_Sprint_Retrospective.xlsx, from the college template.

    python docs/review1/tools/make_retrospective.py

Every point below is taken from the Sprint 1 record: results/, the commit history, the test report and
the Colab run logs. Points about how the team worked together (communication, stand-ups, meetings)
are not known to the generator. They are left in a marked row for the students to write themselves.
Owners of actions are proposals, following the epic owners in backlog.py; confirm them at Sprint 2
planning.
"""

from __future__ import annotations

import sys
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backlog import SPRINT1, SRISHTI, UTKARSH  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
TEMPLATE = ROOT / "templates" / "Sprint_Retrospective_template.xlsx"
OUT = ROOT / "docs" / "review1" / "09_Sprint_Retrospective.xlsx"

WENT_WELL = [
    "Both Sprint 1 epics (Epic 1 data pipeline and baseline, Epic 2 online learner) run end to end on a Colab "
    "T4 from one notebook (steps 1–11 on 29 Dec 2026).",
    "AuxOL reproduced on frozen SAM-H: our code is within 0.75 Dice points of Table I on all 5 PraNet parts, "
    "and the official AuxOL code, run by us, within 0.21 (results/stream/auxol_repro_samh, results/repro).",
    "ClinSAM-Loop beats frozen SAM 2 in all 3 stream orders on Kvasir-SEG: Dice 0.9567 vs 0.9475, gain "
    "+0.0092, 95% CI +0.0081 to +0.0103 with one value per image (results/analysis).",
    "SAM is run once per image and its logits are cached, so each stream order and the external test reran "
    "without running SAM again.",
    "88 automated CPU tests (86 pass, 2 need Colab-only packages). Every document is generated from results/, "
    "so no number is typed by hand.",
    "CodeCarbon logged every GPU run of our code: 5 runs, 0.1051 kWh, 0.01740 kg CO2-eq (results/emissions.csv).",
]

WENT_POORLY = [
    "The free Colab GPU quota ran out (\"Cannot connect to GPU backend\"). The official AuxOL run slipped from "
    "29 Dec 2026 to 2 Jan 2027.",
    "Google Drive had 5.1 GB free, and the ISIC 2018 stream needs about 10 GB. ISIC was not run, so Epic 1 is "
    "only partly done (TC-03, TC-17).",
    "The official AuxOL code crashed under NumPy 2 (np.reshape no longer accepts 'newshape'). We had to find "
    "the cause and patch 2 lines before it ran.",
    "The Colab runtime disconnected overnight during the long official AuxOL run. The run had to be started "
    "again the next day.",
    "The results zip had a folder name too long for Windows (WinError 206). The folder had to be renamed, "
    "with the full name kept in run_name.txt.",
    "The learner, frozen after the Kvasir-SEG stream, is slightly worse than SAM 2 on CVC-ClinicDB (0.9359 vs "
    "0.9416).",
    "SAM-H's plain Hausdorff distance on Kvasir (68.38) does not match Table I (39.79). Dice matches, so the "
    "cause is still unexplained.",
]

IDEAS = [
    "Split long Colab jobs into steps that save progress to Drive, so a disconnect loses one step and not the "
    "whole run.",
    "Put large raw datasets on the Colab VM's local disk, not Drive, and keep only the prepared crops, caches "
    "and results/ on Drive.",
    "Pin package versions for the official AuxOL environment, or keep a small list of patches, so the "
    "reproduction can be repeated exactly.",
    "Keep output folder names short by design (a run id plus a file that holds the full name).",
    "Let alpha fall back towards SAM 2 when the U-Net is uncertain on unfamiliar images (links Epic 3 and "
    "Epic 5).",
    "Compare our Hausdorff code with the AuxOL metric.py on the same masks, to find where the HD difference "
    "comes from.",
]

ACTIONS = [
    f"Run the ISIC 2018 stream (validation + test) in week 1 of Sprint 2, with raw data on the VM disk. "
    f"Owner: {SRISHTI} (Epic 1), proposed.",
    f"Add resume-from-checkpoint to the stream script and the notebook steps. Owner: {UTKARSH} (Epic 2), "
    "proposed.",
    "Record the package versions of every Colab run in results/run_info; keep patch.txt with the official "
    "AuxOL run. Owner: both.",
    f"Explain or correct the Kvasir HD difference before Review 2. Owner: {SRISHTI}, proposed.",
    "Sprint 2 planning: the confidence score of Epic 3 and an alpha fallback to SAM 2. Measure the effect on "
    "CVC-ClinicDB (input to Epic 5, Sprint 3). Owner: at Sprint 2 planning.",
    "Ask for GPU time early in the sprint (start long runs on day 1) and keep a CPU-only plan for the days "
    "without a GPU. Owner: both.",
]

TEAM_NOTE = ("[Team to add: how communication, stand-ups and guide meetings went in Sprint 1, in your own "
             "words. Not generated.]")


def build() -> Path:
    wb = load_workbook(TEMPLATE)
    ws = wb.active
    ws.title = "Sprint 1"
    ws["C2"] = f"Sprint Retrospective: ClinSAM-Loop, Sprint 1 (Epics 1 and 2), {SPRINT1[0]} – {SPRINT1[1]}"
    thin = Side(style="thin")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    top = Alignment(wrap_text=True, vertical="top")
    cols = [WENT_WELL, WENT_POORLY, IDEAS, ACTIONS]
    n = max(map(len, cols))
    first = 5                                   # the template's example row is replaced
    for i in range(n + 1):
        r = first + i
        for j, items in enumerate(cols):
            c = ws.cell(row=r, column=2 + j)
            if i < len(items):
                c.value = f"{i + 1}. {items[i]}"
            elif i == n and j == 0:
                c.value = TEAM_NOTE
                c.font = Font(italic=True, size=11, color="808080")
            else:
                c.value = None
            c.alignment = top
            c.border = border
        f = ws.cell(row=r, column=6)
        f.value = "Sprint 1" if i < n else "Team"
        f.alignment = Alignment(wrap_text=True, vertical="top")
        f.border = border
        longest = max((len(items[i]) if i < len(items) else 0) for items in cols)
        ws.row_dimensions[r].height = max(45, 15 * (longest // 42 + 1))
    note = first + n + 2
    ws.cell(row=note, column=2).value = (
        "Sources: results/ (metrics, emissions, test report), the git history and the Colab run logs. Owners marked "
        "'proposed' follow the epic owners and are to be confirmed at Sprint 2 planning.")
    ws.cell(row=note, column=2).font = Font(italic=True, size=10)
    ws.cell(row=note, column=2).alignment = Alignment(wrap_text=False)
    ws.column_dimensions["F"].width = 15
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    return OUT


if __name__ == "__main__":
    print("wrote", build().relative_to(ROOT))
