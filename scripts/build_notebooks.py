"""Build the Colab notebooks from src/nbXX_*.py + src/runtime.py.

Source format (one file per notebook):

    #%% md
    # Markdown text …
    #%% code
    print("python")
    #%% setup            <- expands into the provider picker + inlined runtime

Run:  python scripts/build_notebooks.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUT = ROOT / "notebooks"

RUNTIME = (SRC / "runtime.py").read_text()

PICKER = '''#@title 1️⃣ Pick your LLM provider { display-mode: "form" }
#@markdown Add your key in Colab → 🔑 **Secrets** (left sidebar) as `OPENAI_API_KEY` or `GEMINI_API_KEY`
#@markdown and toggle *Notebook access* on. Otherwise you'll be prompted to paste it.
PROVIDER = "openai"  #@param ["openai", "gemini"]'''

INIT = '''#@title 3️⃣ Connect to the model
llm = LLM(PROVIDER)          # swap models: LLM("gemini", chat_model="gemini-3.5-flash-lite")
print(llm)
print("smoke test →", llm.ask("Reply with exactly: ready"))'''


def code_cell(src: str, form: bool = False) -> dict:
    cell = {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.strip("\n").splitlines(keepends=True)}
    if form:
        cell["metadata"]["cellView"] = "form"
    return cell


def md_cell(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


def setup_cells(packages: str) -> list[dict]:
    return [
        code_cell(PICKER, form=True),
        code_cell(f"#@title 2️⃣ Install packages + load the lab runtime (click ▶ — code is hidden)\n"
                  f"%pip install -q {packages}\n\n{RUNTIME}", form=True),
        code_cell(INIT, form=True),
    ]


def build(path: Path) -> Path:
    text = path.read_text()
    m = re.search(r"^# PACKAGES: (.+)$", text, re.M)
    packages = m.group(1).strip() if m else '"openai>=1.40" numpy'
    title = re.search(r"^# TITLE: (.+)$", text, re.M).group(1).strip()
    cells: list[dict] = []
    for kind, body in re.findall(r"^#%% (md|code|setup)\n(.*?)(?=^#%% |\Z)", text, re.S | re.M):
        if kind == "md":
            cells.append(md_cell(body))
        elif kind == "code":
            if body.strip():
                cells.append(code_cell(body))
        else:
            cells.extend(setup_cells(packages))
    for i, c in enumerate(cells):
        c["id"] = f"{path.stem[:4]}-{i:03d}"
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"colab": {"provenance": [], "toc_visible": True, "name": title},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}},
          "cells": cells}
    out = OUT / (path.stem.replace("nb", "", 1) + ".ipynb")
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    return out


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for src in sorted(SRC.glob("nb*.py")):
        print("built", build(src).relative_to(ROOT))
