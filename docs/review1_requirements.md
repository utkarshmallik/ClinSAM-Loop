# Review 1 requirements (from the college documents in `reference/`)

- **Date:** 9 January 2027, in person, dress code. **Weightage:** 10% of CLA. **Target:** RRL 3–4.
- **Presentation:** 20 minutes including a live demo, then panel questions. Every member presents their own part and is **marked individually**.
- Meet the guide twice a week; get the **Project Validation Form signed** before the review.
- Projects are tracked in **Microsoft Planner**; daily stand-ups recorded in **OneNote**.
- Sprint plan must have **at least three sprints**; Sprint 1 must show **at least 20% progress** towards the overall objectives.

## The 12 deliverables (put generated files in `docs/review1/`)
| # | Deliverable | Expected content | Output file | Template |
|---|---|---|---|---|
| 1 | Research objectives as epics | Review 0 objectives, refined, entered in MS Planner as epics | `01_epics_backlog.xlsx` + `planner_import.csv` | — |
| 2 | Product backlog | User stories per epic: "As a researcher, I want …, so that …", each with acceptance criteria, MoSCoW priority | same file | Sample report Ch. 1.5 |
| 3 | Sprint 1 plan | Epics chosen (1 and 2), tasks from their stories, owner and dates per task; release plan for Sprints 1–3 | `03_sprint_plan.xlsx` | — |
| 4 | Daily scrum reports | One stand-up per working day (done, next, blockers) in OneNote. **Students write these themselves.** Provide a OneNote page template only. | `04_standup_template.md` | — |
| 5 | Architecture document | HLD + LLD with descriptions; every diagram has a legend; chosen style (monolithic / microservices / event-driven / serverless) with alternatives compared; use case, class, DFD, component, sequence, deployment diagrams | `05_Architecture_Document.docx` | `templates/Architecture_Document_template.docx` |
| 6 | Functional document | Each module of the method: inputs, processing, outputs; plus the template's sections (intro, goal, demography, processes, features with user stories, authorization matrix, assumptions) | `06_Functional_Document.docx` | `templates/Functional_Document_template.docx` |
| 7 | Implementation and demo | Epics 1–2 implemented and demonstrated with preliminary results | code + `app/demo.py` | — |
| 8 | Functional test cases and result analysis | Feature, test case, steps, expected, actual, status, notes; plus analysis of results vs metrics and baselines | `08_Functional_Test_Cases.xlsx` + `08_Result_Analysis.docx` | `templates/Functional_Test_Case_template.xlsx` |
| 9 | Sprint retrospective | What went well / poorly / ideas / actions for Sprint 2 | `09_Sprint_Retrospective.xlsx` | `templates/Sprint_Retrospective_template.xlsx` |
| 10 | RRL declaration | Current RRL (3 or 4) with evidence for each level claimed (RRL 1–2 shown at Review 0) | `10_RRL_Declaration.docx` | — |
| 11 | Initial research article | IEEE format draft: problem, related work, methodology, preliminary results | `11_Research_Article_Draft.docx` (+ LaTeX optional) | IEEE conference template |
| 12 | Sustainability set-up | Carbon tool installed, one experiment logged | `results/emissions.csv` + `12_Carbon_Log.md` | — |
| – | Review PPT | Order below | `Review1_PPT.pptx` | Reuse `reference/Review0_PPT.pptx` look |
| – | Project Handbook | Fill title, supervisor, students, problem, assumptions, stakeholders, division of work, Sprint 1 meeting record | `Project_Handbook.docx` | `templates/Project_Handbook_template.docx` |
| – | Project Validation Form | Fill sections A–F; signatures left blank | `Major_Project_Validation_Form.docx` | `templates/Major_Project_Validation_Form_template.docx` |

## PPT order (20 min)
1. Title, team, supervisor · 2. Recap of problem, gap, objectives and changes since Review 0 · 3. Epics and product backlog (Planner) · 4. Sprint 1 plan · 5. Daily scrum summary · 6. Architecture HLD and LLD · 7. Module description · 8. Demo · 9. Test cases and result analysis · 10. Retrospective and Sprint 2 plan · 11. RRL declaration with evidence · 12. Research article progress and sustainability set-up.

## RRL
- **RRL 3 Methodology Design:** method designed; datasets, tools, baselines, metrics selected. Evidence: epics with user stories, architecture (HLD/LLD), functional document, experimental plan.
- **RRL 4 Preliminary Experiments:** 1–2 epics implemented and demonstrated; early results; test cases with result analysis.
- Claim a level only with evidence for it and every level below.

## Rubric (10 marks, individual)
| Indicator | Marks | Excellent looks like |
|---|---|---|
| PO2 Problem analysis | 1 | Gap, modules, algorithms, parameters clearly identified, match objectives, explained confidently |
| PO3 System requirements | 1 | Complete researcher user stories with testable acceptance criteria and priorities, traced to requirements |
| PO3 Design alternatives | 1 | Method/architecture chosen after comparing alternatives against clear criteria; HLD/LLD with legends; alternative methods, datasets, baselines compared |
| PO4 Experiments | 2 | Sprint 1 scope implemented and demonstrated; results analysed; own part works and is explained |
| PO9 Teamwork | 1 | Owns epics/tasks; attends every stand-up; weekly supervisor meetings |
| PO10 Documents | 1 | All documents complete, logically organised, correctly formatted |
| PO10 Presentation | 2 | Presents own part clearly; states RRL with evidence; answers all questions |
| PO11 Project management | 1 | Sprint plan in Planner with tasks, owners, dates; daily OneNote updates |

## Submission checklist
Review PPT · Project Handbook · Project Validation Form (signed) · Initial research article (IEEE) · Epics and product backlog · Sprint 1 plan with tasks · Daily scrum reports (OneNote) · Architecture document · Functional document · Functional test case document and result analysis · Sprint retrospective · RRL declaration with evidence · Carbon measurement tool test log.

## Notes
- The patent disclosure form is not on the research checklist; the Validation Form only needs a publication plan (target venue and date).
- The Validation Form template prints months like "Jan 2028"; use the real dates (Review 1 = Jan 2027).
