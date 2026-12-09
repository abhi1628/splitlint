"""Print labelling context for precision_sample.jsonl rows. ctx.py STRATUM [start] [count]"""
import json, sys
from pathlib import Path
root = Path("/tmp/corpus/gitlab")
stratum = sys.argv[1]; start = int(sys.argv[2]) if len(sys.argv) > 2 else 0; count = int(sys.argv[3]) if len(sys.argv) > 3 else 25
import os
rows = [json.loads(l) for l in open(os.environ.get("SAMPLE", "/tmp/study/precision_sample.jsonl"))]
rows = [r for r in rows if r["stratum"] == stratum][start:start + count]
def cell_src(nb, i):
    src = nb["cells"][i - 1].get("source", "")
    return ("".join(src) if isinstance(src, list) else src).splitlines()
for k, r in enumerate(rows, start):
    p = root / r["file"]
    print(f"##### [{k}] {r['file']} cell={r['cell']} line={r['line']}\n{r['message']}")
    if p.suffix == ".ipynb":
        nb = json.loads(p.read_text(errors="replace"))
        L = cell_src(nb, r["cell"])
    else:
        L = p.read_text(errors="replace").splitlines()
    for i in range(max(0, r["line"] - 6), min(len(L), r["line"] + 2)):
        print(("> " if i + 1 == r["line"] else "  ") + L[i][:150])
