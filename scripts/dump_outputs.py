"""Print the text outputs of an executed notebook (for review)."""
import sys, nbformat
nb = nbformat.read(sys.argv[1], as_version=4)
for i, c in enumerate(nb.cells):
    if c.cell_type != "code" or i < 3: continue
    out = "".join(o.get("text", "") or "".join(o.get("data", {}).get("text/plain", "")) for o in c.outputs)
    err = [o for o in c.outputs if o.output_type == "error"]
    print(f"\n#### cell {i}: {c.source.splitlines()[0][:70]}")
    print(out[:int(sys.argv[2]) if len(sys.argv) > 2 else 2500])
    for e in err: print("ERROR", e.ename, e.evalue)
