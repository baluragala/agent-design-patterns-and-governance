"""Execute the notebooks top-to-bottom against a real provider (as Colab would).

    python scripts/run_notebooks.py --provider openai  [--only 01] [--env path/to/.env]

Executed copies are written to reference_runs/<provider>/ so you can show learners
real output. Keys come from the environment (or --env file); nothing is printed.
"""
from __future__ import annotations

import argparse, os, re, sys, time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
_PATHS = re.compile(r"(/Users|/home|/private|/var/folders|/tmp)/[^\s'\"]*")


def sanitize(nb):
    """Drop pip noise and machine-specific paths so reference runs are safe to publish."""
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        if "%pip install" in cell.source:
            cell.outputs = []
        for out in cell.get("outputs", []):
            if "text" in out:
                out["text"] = _PATHS.sub("<path>", out["text"])
            if "traceback" in out:
                out["traceback"] = [_PATHS.sub("<path>", t) for t in out["traceback"]]
            for k, v in out.get("data", {}).items():
                if isinstance(v, str):
                    out["data"][k] = _PATHS.sub("<path>", v)
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["openai", "gemini"], required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--env", default="")
    args = ap.parse_args()
    if args.env:
        for line in Path(args.env).read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    out_dir = ROOT / "reference_runs" / args.provider
    out_dir.mkdir(parents=True, exist_ok=True)
    ok = True
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        if args.only and not path.name.startswith(args.only):
            continue
        nb = nbformat.read(path, as_version=4)
        for cell in nb.cells:  # select provider exactly as a learner would in the form
            if cell.cell_type == "code" and 'PROVIDER = "openai"' in cell.source:
                cell.source = cell.source.replace('PROVIDER = "openai"', f'PROVIDER = "{args.provider}"')
        workdir = out_dir / "workdir"
        workdir.mkdir(exist_ok=True)
        t = time.time()
        try:
            t_cell = [time.time()]

            def progress(cell, cell_index, **_):
                print(f"   cell {cell_index:>3}  {time.time() - t_cell[0]:5.0f}s", file=sys.stderr, flush=True)
                t_cell[0] = time.time()

            NotebookClient(nb, timeout=900, kernel_name="python3", on_cell_complete=progress,
                           resources={"metadata": {"path": str(workdir)}}).execute()
            status = "OK"
        except Exception as e:  # keep partial output for debugging
            lines = [l for l in str(e).splitlines() if re.search(r"Error|Exception", l)]
            status = f"FAILED: {(lines[-1] if lines else type(e).__name__)[:300]}"
            ok = False
        nbformat.write(sanitize(nb), out_dir / path.name)
        print(f"{path.name:<32} {args.provider:<7} {time.time() - t:6.0f}s  {status}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
