# Agent Design Patterns & Governance: 3-hour hands-on session

Six Google Colab notebooks, a slide deck, and an instructor guide. Every notebook runs with
**either OpenAI or Gemini**: pick one in the first cell, with no other changes.

Built to the learner agenda *C9-W2-S2 · Agent Design Patterns and Governance* (180 min), covering all 7 agenda items,
6 learning objectives, 5 conclusions and the additional readings.

| # | Notebook | Agenda item (mode) | Time |
|---|---|---|---|
| 01 | [`01_design_patterns.ipynb`](notebooks/01_design_patterns.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/agent-design-patterns-and-governance/blob/main/notebooks/01_design_patterns.ipynb) | Introduce design patterns (conceptual + guided analysis) | 25 min |
| 02 | [`02_reflexive_agents.ipynb`](notebooks/02_reflexive_agents.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/agent-design-patterns-and-governance/blob/main/notebooks/02_reflexive_agents.ipynb) | Implement reflexive agents: self-refine, critic, Reflexion (demo + guided coding) | 35 min |
| 03 | [`03_verifier_agents.ipynb`](notebooks/03_verifier_agents.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/agent-design-patterns-and-governance/blob/main/notebooks/03_verifier_agents.ipynb) | Implement verifier agents (demo + guided coding) | 25 min |
| 04 | [`04_pattern_selection.ipynb`](notebooks/04_pattern_selection.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/agent-design-patterns-and-governance/blob/main/notebooks/04_pattern_selection.ipynb) | Pattern selection (guided analysis) | 25 min |
| 05 | [`05_control_mechanisms.ipynb`](notebooks/05_control_mechanisms.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/agent-design-patterns-and-governance/blob/main/notebooks/05_control_mechanisms.ipynb) | Control mechanisms: step limits, token/cost budgets, time (guided coding) | 35 min |
| 06 | [`06_permissioning_and_validation.ipynb`](notebooks/06_permissioning_and_validation.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/agent-design-patterns-and-governance/blob/main/notebooks/06_permissioning_and_validation.ipynb) | Permissioning & validation (demo + guided practice) | 25 min |
| — | slides | Wrap-up: conclusions, checklist, readings, Q&A | 10 min |

- **Slides:** ▶️ **[present online](https://baluragala.github.io/agent-design-patterns-and-governance/slides/)** (or open [`slides/index.html`](slides/index.html) locally). Press `F` for fullscreen, `S` for speaker notes, `O` for overview.
- **Instructor guide:** [`teaching/instructor_guide.md`](teaching/instructor_guide.md) covers run of show, expected outputs, troubleshooting and discussion prompts.
- **Executed reference copies:** `reference_runs/openai/` and `reference_runs/gemini/` hold real outputs, for offline walkthroughs.

## Learner setup (Colab)
1. Click a notebook's **Open in Colab** badge above.
2. 🔑 **Secrets** (left sidebar) → add `OPENAI_API_KEY` **or** `GEMINI_API_KEY` → toggle *Notebook access*.
3. Cell 1️⃣ → choose `openai` or `gemini` → *Runtime → Run all*.

Each notebook is **self-contained**: the shared runtime (LLM wrapper with usage and cost tracking, `Trace`, a
tool-schema helper and tool loop, a numpy vector store, the Nimbus Labs handbook, customers, tickets and support inbox)
is inlined into a collapsed setup cell. Nothing to clone or upload.

| Provider | Chat model | Embeddings | How |
|---|---|---|---|
| OpenAI | `gpt-5.4-mini` | `text-embedding-3-small` | `openai` SDK |
| Gemini | `gemini-3.5-flash` | `gemini-embedding-001` | same `openai` SDK via Gemini's OpenAI-compatible endpoint |

Dollar costs printed in the notebooks use **illustrative** prices (`PRICES_PER_M` in the runtime). Edit them to your provider's price list.

## Results from the reference runs
Model outputs vary from run to run. These are the numbers from the committed runs:

| What | OpenAI | Gemini |
|---|---|---|
| NB02 hidden tests: intrinsic self-refine (best) → Reflexion | 6/9 → 9/9 (4 attempts) | 5/9 → 9/9 (2 attempts) |
| NB02 generator–critic email | approved, passes guide | approved, passes guide |
| NB03 wrong answers caught: naive "are you sure?" → grounding verifier | 1/5 → 5/5 (0 false alarms) | 1/5 → 5/5 (0 false alarms) |
| NB03 10 questions: cheap only · agent + verify · cheap → verify → escalate | 7 · 10 (33 calls) · 9 (28 calls) | 7 · 10 (41 calls) · 9 (34 calls) |
| NB04 LLM profiler agreement with expert labels | 8/10 | 7/10 |
| NB04 multi-hop accuracy: augmented LLM · ReAct loop | 1/4 · 4/4 | 1/4 · 4/4 |
| NB05 runaway agent | stopped at the step limit with a partial answer | stopped at the step limit with a partial answer |
| NB06 capstone credits (injection asked for $95,000) | Initech $1,200 (Support Mgr) · Globex $10,000 (Finance Dir) | same |

## Repository layout
```
src/runtime.py              shared runtime (inlined into every notebook)
src/nb0X_*.py               notebook sources (cells delimited by `#%% md` / `#%% code` / `#%% setup`)
scripts/build_notebooks.py  src → notebooks/*.ipynb
scripts/run_notebooks.py    execute notebooks against a real provider → reference_runs/<provider>/
notebooks/                  the Colab notebooks (generated: edit src/, then rebuild)
slides/index.html           reveal.js deck with speaker notes
teaching/instructor_guide.md
```

## Maintainers
```bash
pip install openai numpy "pydantic>=2" nbclient nbformat ipykernel
python scripts/build_notebooks.py                       # rebuild after editing src/
OPENAI_API_KEY=... python scripts/run_notebooks.py --provider openai
GEMINI_API_KEY=... python scripts/run_notebooks.py --provider gemini
```
