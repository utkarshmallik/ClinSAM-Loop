# The Review 1 documents: RRL, carbon log, retrospective, forms, article and slides

## What they are
- **10_RRL_Declaration.docx** claims **RRL 4** and lists the evidence for RRL 1–4.
  - Rule from the college: you claim a level only if every level below it is also shown.
- **12_Carbon_Log.md** covers CodeCarbon.
  - It measures CPU, GPU and RAM energy during each run, then multiplies by the grid's carbon intensity.
  - Logged: 5 GPU runs, 0.1051 kWh and 0.0174 kg CO2-eq in total.
- **09_Sprint_Retrospective.xlsx** has four columns: went well, went poorly, ideas, actions.
  - The points come from the project record (Colab logs, commits, results).
  - One row is left blank for your own points on teamwork.
- **Project_Handbook.docx** and **Major_Project_Validation_Form.docx** are the college forms.
  - They are filled in from the brief, the backlog and the results.
  - Phone numbers, e-mails, photos, signatures, the meeting record and the publication venue are blank. `make_forms.py` prints the list.
- **11_Research_Article_Draft.docx** and **article/clinsam_loop.tex** are one IEEE draft in two formats.
  - The `.tex` file has not been compiled. Upload the `article/` folder to Overleaf to compile it.
- **Review1_PPT.pptx** has 19 slides in the Review 0 style.
  - Each slide names its presenter at the bottom left.
  - The speaker notes say what to cover on each slide.

## Why everything is generated
Every document is built by a script in `docs/review1/tools/` that reads `results/`. If a result changes, rerun the script and every document changes with it. No number is ever typed by hand, so the documents can't disagree with each other.

## Statistics fix (deliverable 8)
Each image now gets **one** gain: its gain averaged over the 3 stream orders.
- Before, the three orders were tested separately. Pooling them would have counted each image three times, which makes the test look stronger than it is.
- With one value per image, n = 1,000: mean gain +0.0092, 95% CI +0.0081 to +0.0103, Wilcoxon p ≈ 4e-92.
- The conclusion is the same: the gain is real.

## Panel questions
1. **Why RRL 4 and not 5?** RRL 5 needs full experiments on the full data. ISIC 2018 and Epics 3–5 are not done yet.
2. **Is 0.017 kg CO2-eq a lot?** No. That is all of Sprint 1's logged GPU work, about 86 minutes on a T4. Caching SAM 2 once per image keeps reruns cheap, because a rerun only trains the small U-Net.
3. **What did the carbon log leave out?** The official AuxOL run (about 41 minutes), which runs outside our wrapper, plus setup and downloads. The data centre's cooling is also missing, because PUE is taken as 1.0. So the total is a lower bound.
4. **Why is the external test worse, and is that bad?** The U-Net learned at one hospital (Kvasir-SEG, Norway) and was frozen, then used at another (CVC-ClinicDB, Barcelona). It doesn't transfer for free. We report it openly; Epic 5 in Sprint 3 deals with it.
5. **Where will you publish?** Not decided yet. Decide with the guide and write the venue into the Validation Form and the Handbook.
