# Start here: building ClinSAM-Loop in Claude Code today

Do the steps in order. Paste each prompt into Claude Code exactly as written, wait until it finishes, check what it did, then paste the next one.

## Part A — set up (15 minutes)

1. **Unzip this folder** somewhere easy, e.g. `Documents/clinsam-loop`.
2. **Install Git** (Windows: git-scm.com, keep the defaults). Mac already has it.
3. **Install Claude Code.**
   - Windows (PowerShell): `irm https://claude.ai/install.ps1 | iex`
   - Mac/Linux (Terminal): `curl -fsSL https://claude.ai/install.sh | bash`
4. **Create the GitHub repo:** on github.com make a new **empty** repository named `clinsam-loop` (no README, no .gitignore). Copy its URL.
5. **Open the folder in a terminal** and start Claude Code:
   ```
   cd Documents/clinsam-loop
   claude
   ```
   Sign in when it asks. It reads `CLAUDE.md` automatically, so it already knows the whole project.

## Part B — the prompts

### Prompt 1: read everything and plan
```
Read CLAUDE.md, docs/project_brief.md, docs/review1_requirements.md, the base paper in reference/, and every template in templates/. Then tell me in a short list: (1) what you will build today, in order, (2) anything in the documents that is unclear or contradictory, (3) what I must do myself. Don't write code yet.
```

### Prompt 2: git and GitHub
```
Initialise git here, add a .gitignore for Python (ignore data/, cache/, checkpoints, .env; keep results/), make the first commit, and connect it to my GitHub repo <PASTE YOUR REPO URL>. Push it. If push needs a login, walk me through it.
```

### Prompt 3: Epic 1 — data pipeline
```
Build Epic 1 part 1: src/clinsam/data.py, scripts/prepare_data.py, configs for the 4 datasets, and CPU tests with synthetic images. Follow CLAUDE.md exactly. Write the official download source for each dataset in the README and say which ones need a manual download. Run the tests, commit, push, then write docs/learn/data.md and explain it to me simply.
```

### Prompt 4: Epic 1 — SAM 2 baseline
```
Build Epic 1 part 2: sam2_wrapper.py, cache.py, metrics.py (Dice, IoU, HD95) and scripts to cache SAM 2 logits and run the SAM 2-only baseline. Tests must mock SAM 2 so they run on CPU. Run the tests, commit, push, write docs/learn/sam2_baseline.md and explain it to me.
```

### Prompt 5: Epic 2 — online learner
```
Build Epic 2: unet.py and auxol.py (fusion, adaptive alpha, online batch with lowest-loss replacement, Dice+BCE, AdamW 5e-4), and scripts/run_stream.py with the prequential protocol, 3 seeds and the external test, plus plotting. Check the official AuxOL code page for steps per sample. Add CodeCarbon logging. Tests on CPU with cached fake logits. Commit, push, write docs/learn/online_learner.md and explain it to me.
```

### Prompt 6: Colab notebook and demo
```
Write notebooks/colab_run.ipynb that runs everything on a Colab T4 (clone repo, install, mount Drive, prepare, cache, baseline, stream, plots, zip results). Then build app/demo.py in Gradio as described in CLAUDE.md, working from results/ and cached logits. Give me exact step-by-step instructions for putting the datasets on Google Drive and running the notebook. Commit and push.
```

### Prompt 7 — YOU: run on Colab (the slow part)
Follow Claude Code's Drive and Colab instructions. Start with **Kvasir-SEG + CVC-ClinicDB**; do ISIC 2018 + PH2 if time allows. Download `results.zip`, unzip into the repo's `results/`, then:
```
I've copied the Colab results into results/. Check they look sane (no NaNs, baseline vs ours, 3 seeds), summarise them for me in plain words, and commit and push them. If anything looks wrong, tell me what to rerun.
```

While Colab runs, carry on with prompts 8–13; they fill in results automatically, or leave [PENDING] if results aren't ready.

### Prompt 8: planning documents
```
Make deliverables 1–4 in docs/review1/: the 5 epics, researcher user stories with acceptance criteria and MoSCoW priority, the Sprint 1 plan (Epics 1–2, tasks, owners, dates 29 Dec 2026 – 9 Jan 2027) plus a release plan for Sprints 2 and 3, a CSV I can import or copy into MS Planner, and a OneNote stand-up template. Owners: <Utkarsh = Epic 2, Srishti = Epic 1, or tell it your split>. Then tell me step by step how to set up the Planner board.
```

### Prompt 9: architecture document
```
Make deliverable 5 using templates/Architecture_Document_template.docx: chosen architecture style with a comparison table of the alternatives, HLD and LLD, and use case, class, DFD, component, sequence and deployment diagrams as images with legends. Also compare alternative methods, datasets and baselines (the rubric marks this). Teach me the HLD in 5 minutes afterwards.
```

### Prompt 10: functional document
```
Make deliverable 6 using templates/Functional_Document_template.docx, with every module described as input → processing → output, matching the code.
```

### Prompt 11: tests, results, retrospective, RRL, forms
```
Make deliverables 8, 9, 10 and 12, and fill the Project Handbook and Validation Form from templates/. Test cases come from our real pytest tests and experiments; Actual and Status come from real runs only. Result analysis compares ours vs SAM 2 alone against our objectives. Leave signatures, mobile numbers and anything you don't know blank and list them for me.
```

### Prompt 12: IEEE article draft
```
Write deliverable 11: a first draft research article in IEEE conference format (abstract, introduction, related work, methodology, experimental setup, preliminary results, conclusion and future work, references). Use only the references in docs/project_brief.md plus SAM and SAM 2. Numbers from results/ only. Make a .docx and, if you can, a LaTeX version.
```

### Prompt 13: PPT
```
Make Review1_PPT.pptx in the order in docs/review1_requirements.md, in the same visual style as reference/Review0_PPT.pptx. Mark on each slide who presents it (Utkarsh or Srishti). Render it to images and check every slide for overflow.
```

### Prompt 14: teach me and mock viva
```
Teach me the whole project for the review: a 2-minute explanation, then my own part in depth. Then act as a strict 60-year-old panel member and ask me 15 questions one at a time, waiting for my answer and correcting me each time.
```

## Part C — things only you can do
- [ ] Create the MS Planner board and paste in the epics, stories and tasks (Prompt 8 tells you how).
- [ ] **Daily stand-up in OneNote from today until 9 Jan**, every working day, both of you. Don't backfill dates.
- [ ] Run the Colab notebook and bring the results back (Prompt 7).
- [ ] Meet Dr. Abirami twice a week; get the Validation Form signed before 9 Jan.
- [ ] Confirm the carbon tool chosen at Review 0 (CodeCarbon is assumed).
- [ ] Each of you practises your own part and the demo.
