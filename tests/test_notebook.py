"""Checks on notebooks/colab_run.ipynb that can run on a laptop (the notebook itself needs Colab)."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "colab_run.ipynb"
spec = importlib.util.spec_from_file_location("mk", ROOT / "notebooks" / "make_colab_notebook.py")
mk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mk)

NOT_OURS = {"--no-check-certificate", "--ff-only", "--query-gpu", "--format"}   # wget, git, nvidia-smi flags


def code_cells():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_is_generated_from_the_script():
    assert json.loads(NB.read_text(encoding="utf-8")) == mk.build(), \
        "run: python notebooks/make_colab_notebook.py"


def test_cells_compile_and_have_no_outputs():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            compile("".join(c["source"]), f"cell {i}", "exec")
            assert c["outputs"] == []


def test_script_flags_and_configs_exist():
    for src in code_cells():
        if "main.py" in src:                     # the official AuxOL code has its own flags
            continue
        scripts = re.findall(r"(scripts|app)/(\w+)\.py", src)
        if not scripts:
            continue
        text = "".join((ROOT / d / f"{s}.py").read_text(encoding="utf-8") for d, s in scripts)
        for flag in set(re.findall(r"(?<![\w-])(--[a-z][a-z-]+)", src)) - NOT_OURS:
            assert f'"{flag}"' in text, f"{flag} is not an option of {scripts}"
        for cfg in re.findall(r"configs/[\w/]+\.yaml", src):
            assert (ROOT / cfg).exists(), cfg


def test_order_kvasir_and_reproduction_before_isic():
    src = "\n".join(code_cells())
    i_kvasir = src.index("--streams kvasir")
    i_repro = src.index("auxol_repro_samh.yaml --deterministic")
    i_official = src.index("python main.py")
    i_isic = src.index("isic2018_valtest.yaml")
    assert i_kvasir < i_repro < i_official < i_isic < src.index("--streams isic2018")
