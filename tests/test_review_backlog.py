"""Checks on the Review 1 backlog data (docs/review1/tools/backlog.py), which feeds the backlog and
sprint workbooks, the Planner CSV and the functional document. Pure Python: no docx/openpyxl needed."""

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "review1" / "tools"))
from backlog import EPICS, SPRINT1, STORIES, TASKS  # noqa: E402

MOSCOW = {"Must", "Should", "Could", "Won't"}
ROOT = Path(__file__).resolve().parents[1]


def _d(s):
    return datetime.strptime(s, "%d %b %Y")


def test_ids_are_unique():
    for items in ([e["id"] for e in EPICS], [s["id"] for s in STORIES], [t[0] for t in TASKS]):
        assert len(items) == len(set(items))


def test_every_story_is_complete_and_traced():
    epic_ids = {e["id"] for e in EPICS}
    for s in STORIES:
        assert s["epic"] in epic_ids
        assert s["moscow"] in MOSCOW
        assert s["story"].startswith("As a ")
        assert s["ac"] and all(a.strip() for a in s["ac"])
        assert s["traces"].strip()


def test_sprint1_is_epics_1_and_2_only():
    sprint1 = {s["epic"] for s in STORIES if s["sprint"] == "Sprint 1"}
    assert sprint1 == {"E1", "E2"}


def test_tasks_have_owner_story_and_dates_inside_sprint1():
    story_ids = {s["id"] for s in STORIES}
    start, end = (_d(x) for x in SPRINT1)
    for tid, story, desc, owner, s, due, status, _ in TASKS:
        assert owner.strip() and desc.strip()
        if story != "-":                    # "-" = review deliverable, no user story
            assert story in story_ids, tid
        assert start <= _d(s) <= _d(due) <= end, tid
        assert status in {"Not started", "In progress", "Completed"}, tid


def test_epic_owners():
    owners = {e["id"]: e["owner"] for e in EPICS}
    assert owners["E1"] == "Srishti Mishra" and owners["E2"] == "Utkarsh Mallik"


def test_functional_test_cases_are_well_formed():
    """Deliverable 8: unique ids, every story exists in the backlog, every pytest name is a real test."""
    import importlib
    import re
    tc = importlib.import_module("make_test_cases")
    ids = [c[0] for c in tc.CASES]
    assert len(ids) == len(set(ids))
    stories = {s["id"] for s in STORIES}
    real = set(re.findall(r"^def (test_\w+)", "\n".join(p.read_text(encoding="utf-8")
                                                        for p in (ROOT / "tests").glob("test_*.py")), re.M))
    for c in tc.CASES:
        assert c[2] in stories, c[0]
        if isinstance(c[4], list):
            assert c[4][0] == tc.A
            missing = [n for n in c[4][1:] if n not in real]
            assert not missing, (c[0], missing)
        else:
            assert callable(c[6]), c[0]
