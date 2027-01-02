# Review 1 deliverables

| # | File | What |
|---|---|---|
| 1 | `01_epics_backlog.xlsx` | 5 epics; researcher user stories with acceptance criteria, MoSCoW and traceability |
| 1 | `planner_import.csv` | Tasks for MS Planner (buckets, owners, dates, priority, labels, checklist) |
| 2 | `04_standup_template.md` | OneNote stand-up page template (the team writes the stand-ups themselves) |
| 3 | `03_sprint_plan.xlsx` | Sprint 1 tasks (29 Dec 2026 – 9 Jan 2027), release plan for Sprints 2–3, timeline |
| – | `PROGRESS.md` | Review 1 progress tracker: what is done, results, what is left, what to show |
| 5 | `05_Architecture_Document.docx` | Style comparison, HLD, LLD, 6 UML/DFD diagrams with legends, alternatives compared |
| 6 | `06_Functional_Document.docx` | Template sections; features with user stories; every module as input → processing → output |
| 8 | `08_Functional_Test_Cases.xlsx` | 39 test cases in the college template (automated + experiment checks), summary, every pytest result |
| 8 | `08_Result_Analysis.docx` | Results vs baselines and Table I, per-image analysis, external test, energy, threats to validity |
| 9 | `09_Sprint_Retrospective.xlsx` | Went well / poorly / ideas / actions from the Sprint 1 record; one row left for the team |
| 10 | `10_RRL_Declaration.docx` | RRL 4 claimed, evidence for RRL 1–4, why RRL 5 is not claimed, signature table (blank) |
| 11 | `11_Research_Article_Draft.docx`, `article/clinsam_loop.tex` | First IEEE-format draft (Word and LaTeX/IEEEtran from one source); compile the .tex on Overleaf |
| 12 | `12_Carbon_Log.md` | CodeCarbon set-up and the log of the 5 Sprint 1 GPU runs |
| – | `Review1_PPT.pptx` | 19 slides in the Review 0 style, in the requirements' order; presenter and speaker notes on each slide (needs reference/Review0_PPT.pptx to rebuild) |
| – | `Project_Handbook.docx`, `Major_Project_Validation_Form.docx` | College forms filled from the brief, backlog and results; personal fields blank (the script prints the list) |

All of them are generated. Edit the data, not the outputs:

- `tools/backlog.py`: epics, stories, tasks and releases (the one source for files 1–3 and the functional document).
- `tools/make_planning.py`: writes the xlsx files, the Planner CSV and the stand-up template.
- `tools/make_diagrams.py`: writes `figures/*.png`.
- `tools/make_arch_doc.py`, `tools/make_functional_doc.py`: write the two Word documents from `templates/`.

```
pip install -r requirements-docs.txt
python docs/review1/tools/make_planning.py
python docs/review1/tools/make_diagrams.py
python docs/review1/tools/make_arch_doc.py
python docs/review1/tools/make_functional_doc.py
python -m pytest -q --junitxml=results/tests/pytest_junit.xml
python scripts/analyse_results.py
python docs/review1/tools/make_test_cases.py
python docs/review1/tools/make_result_analysis.py
python docs/review1/tools/make_rrl_and_carbon.py
python docs/review1/tools/make_retrospective.py
python docs/review1/tools/make_forms.py
python docs/review1/tools/make_article.py
python docs/review1/tools/make_ppt.py
```

Results stay `[PENDING – run notebooks/colab_run.ipynb]` until `results/` has them. Fill in the numbers after the Colab run, not before.
