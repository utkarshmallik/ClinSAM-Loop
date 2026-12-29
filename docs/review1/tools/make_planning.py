"""Deliverables 1-4: 01_epics_backlog.xlsx, planner_import.csv, 03_sprint_plan.xlsx, 04_standup_template.md.

    pip install -r requirements-docs.txt
    python docs/review1/tools/make_planning.py
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from backlog import BOTH, EPICS, RELEASES, SPRINT1, SRISHTI, STORIES, TASKS, UTKARSH

OUT = Path(__file__).resolve().parents[1]
TITLE = "ClinSAM-Loop: Confidence-Aware Learning from Clinician Feedback for Medical Image Segmentation"
TEAM = f"{UTKARSH} (RA2311047010079), {SRISHTI} (RA2311047010102) · Guide: Dr. M. S. Abirami, CINTEL, SRM IST"

HEAD_FILL = PatternFill("solid", fgColor="1F4E79")
MOSCOW_FILL = {"Must": "F8CBAD", "Should": "FFE699", "Could": "C6E0B4", "Won't": "D9D9D9"}
STATUS_FILL = {"Completed": "C6E0B4", "In progress": "FFE699", "Not started": "FFFFFF"}
THIN = Side(style="thin", color="A6A6A6")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def iso(d: str) -> str:
    return datetime.strptime(d, "%d %b %Y").strftime("%Y-%m-%d")


def sheet(wb: Workbook, name: str, title: str, headers: list[str], rows: list[list], widths: list[int],
          fills: dict[int, dict] | None = None, first: bool = False):
    ws = wb.active if first else wb.create_sheet()
    ws.title = name
    ws["A1"] = title
    ws["A1"].font = Font(name="Times New Roman", size=14, bold=True)
    ws["A2"] = TEAM
    ws["A2"].font = Font(name="Times New Roman", size=10, italic=True)
    r0 = 4
    for c, h in enumerate(headers, 1):
        cell = ws.cell(r0, c, h)
        cell.font = Font(name="Times New Roman", bold=True, color="FFFFFF")
        cell.fill = HEAD_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        cell.border = BORDER
    for i, row in enumerate(rows, 1):
        for c, v in enumerate(row, 1):
            cell = ws.cell(r0 + i, c, v)
            cell.font = Font(name="Times New Roman", size=10)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.border = BORDER
            if fills and c in fills and v in fills[c]:
                cell.fill = PatternFill("solid", fgColor=fills[c][v])
    for c, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(c)].width = w
    ws.freeze_panes = ws.cell(r0 + 1, 1)
    ws.auto_filter.ref = f"A{r0}:{get_column_letter(len(headers))}{r0 + len(rows)}"
    return ws


def epics_backlog() -> Path:
    wb = Workbook()
    sheet(wb, "Epics", "Deliverable 1: Research objectives as epics",
          ["Epic", "Name", "Research objective (refined from Review 0)", "How it is measured", "Sprint", "Owner",
           "Note"],
          [[e["id"], e["name"], e["objective"], e["measure"], e["sprint"], e["owner"], e["fallback"]] for e in EPICS],
          [7, 24, 70, 34, 10, 22, 40], first=True)
    sheet(wb, "Product Backlog", "Deliverable 2: Product backlog (researcher user stories)",
          ["Story", "Epic", "User story", "Acceptance criteria (testable)", "MoSCoW", "Sprint", "Traces to",
           "Status (29 Dec 2026)"],
          [[s["id"], s["epic"], s["story"], "\n".join(f"• {a}" for a in s["ac"]), s["moscow"], s["sprint"],
            s["traces"], s["status"]] for s in STORIES],
          [8, 6, 52, 60, 9, 11, 20, 26], fills={5: MOSCOW_FILL})
    counts = {}
    for s in STORIES:
        counts.setdefault(s["epic"], {}).setdefault(s["moscow"], 0)
        counts[s["epic"]][s["moscow"]] += 1
    sheet(wb, "MoSCoW summary", "MoSCoW count per epic (Won't = out of scope for this project)",
          ["Epic", "Must", "Should", "Could", "Won't", "Total"],
          [[e, *(counts[e].get(k, 0) for k in ("Must", "Should", "Could", "Won't")), sum(counts[e].values())]
           for e in counts], [8, 8, 8, 8, 8, 8])
    out = OUT / "01_epics_backlog.xlsx"
    wb.save(out)
    return out


def sprint_plan() -> Path:
    wb = Workbook()
    sheet(wb, "Sprint 1 tasks", f"Deliverable 3: Sprint 1 plan ({SPRINT1[0]} – {SPRINT1[1]}), Epics 1 and 2",
          ["Task", "Story", "Task description", "Owner", "Start", "Due", "Status (29 Dec 2026)", "Evidence / output"],
          [list(t) for t in TASKS], [7, 8, 60, 24, 13, 13, 16, 40], fills={7: STATUS_FILL})
    ws = sheet(wb, "Release plan", "Release plan: Sprints 1–3",
               ["Sprint", "Dates", "Epics", "Sprint goal", "Release", "Exit criteria"],
               [[r["sprint"], r["dates"], r["epics"], r["goal"], r["release"], r["exit"]] for r in RELEASES],
               [10, 30, 16, 60, 40, 40])
    ws.cell(9, 1, "Review 2 and Review 3 dates are not yet announced; the month shown is an estimate.").font = \
        Font(name="Times New Roman", size=10, italic=True)
    # day-by-day view of Sprint 1
    days = ["29 Dec 2026", "30 Dec 2026", "31 Dec 2026", "1 Jan 2027", "2 Jan 2027", "3 Jan 2027", "4 Jan 2027",
            "5 Jan 2027", "6 Jan 2027", "7 Jan 2027", "8 Jan 2027", "9 Jan 2027"]
    dd = [datetime.strptime(d, "%d %b %Y") for d in days]
    rows = []
    for t in TASKS:
        s, e = datetime.strptime(t[4], "%d %b %Y"), datetime.strptime(t[5], "%d %b %Y")
        rows.append([t[0], t[2], t[3].split(";")[0] if ";" not in t[3] else "Both",
                     *["■" if s <= d <= e else "" for d in dd]])
    ws = sheet(wb, "Timeline", "Sprint 1 timeline (■ = planned working days for the task)",
               ["Task", "Description", "Owner", *[d.strftime("%a %d %b") for d in dd]], rows,
               [7, 50, 16, *[8] * len(dd)])
    out = OUT / "03_sprint_plan.xlsx"
    wb.save(out)
    return out


def planner_csv() -> Path:
    """One row per Planner task. Buckets = sprints/epics; labels = epic; priority from MoSCoW."""
    prio = {"Must": "Important", "Should": "Medium", "Could": "Low"}
    story = {s["id"]: s for s in STORIES}
    rows = []
    for t in TASKS:
        tid, sid, desc, owner, start, due, status, evidence = t
        epic = story[sid]["epic"] if sid in story else "Review 1"
        bucket = {"E1": "Sprint 1 – Epic 1 (Srishti)", "E2": "Sprint 1 – Epic 2 (Utkarsh)"}.get(epic, "Sprint 1 – Review 1 deliverables")
        rows.append({"Bucket": bucket, "Task name": f"{tid} {desc}", "Assigned to": owner, "Start date": iso(start),
                     "Due date": iso(due), "Progress": status,
                     "Priority": prio.get(story[sid]["moscow"], "Medium") if sid in story else "Important",
                     "Labels": epic, "Description": (f"{sid}: {story[sid]['story']}" if sid in story else "")
                     + f" Evidence: {evidence}",
                     "Checklist": "; ".join(story[sid]["ac"]) if sid in story else ""})
    for s in STORIES:
        if s["sprint"] in ("Sprint 2", "Sprint 3"):
            rows.append({"Bucket": f"Backlog – {s['sprint']}", "Task name": f"{s['id']} {s['story'][:90]}...",
                         "Assigned to": "", "Start date": "", "Due date": "", "Progress": "Not started",
                         "Priority": prio.get(s["moscow"], "Low"), "Labels": s["epic"], "Description": s["story"],
                         "Checklist": "; ".join(s["ac"])})
    out = OUT / "planner_import.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    return out


STANDUP = """# Daily stand-up – ClinSAM-Loop (OneNote page template)

Copy this into a new OneNote page **each working day**. Page title: `Stand-up – <Day DD Mon YYYY>`.
Write it on the day itself; never backfill an earlier date. Keep each answer to one to three lines.

**Date:** ____ · **Time:** ____ · **Present:** ☐ Utkarsh Mallik ☐ Srishti Mishra · **Sprint:** 1 (29 Dec 2026 – 9 Jan 2027) · **Sprint day:** __ of 12

## Utkarsh Mallik – Epic 2 (online learner)
| | |
|---|---|
| **Done since last stand-up** (task IDs, e.g. T2.7) | |
| **Plan for today** (task IDs) | |
| **Blockers / help needed** | |
| **Evidence** (commit hash, results file, Planner task moved) | |

## Srishti Mishra – Epic 1 (data pipeline and baseline)
| | |
|---|---|
| **Done since last stand-up** (task IDs, e.g. T1.9) | |
| **Plan for today** (task IDs) | |
| **Blockers / help needed** | |
| **Evidence** (commit hash, results file, Planner task moved) | |

## Team
- **Colab runs in progress / finished today:** ____
- **Decisions made today** (and who decided): ____
- **Guide meeting today?** ☐ No ☐ Yes – points discussed: ____
- **Planner updated?** ☐ Yes

---
Tips: link the Planner task for each item; write numbers only if they come from a file in `results/`.
"""


def standup() -> Path:
    out = OUT / "04_standup_template.md"
    out.write_text(STANDUP, encoding="utf-8", newline="\n")
    return out


if __name__ == "__main__":
    for p in (epics_backlog(), sprint_plan(), planner_csv(), standup()):
        print("wrote", p.relative_to(OUT.parents[1]))
