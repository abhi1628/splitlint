"""Print the code around a finding. show.py SCAN.json CODE [N] [SEED] [CORPUS]"""
import json, random, sys
from pathlib import Path
scan, code = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 5
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
root = Path(sys.argv[5] if len(sys.argv) > 5 else "/tmp/corpus/gitlab")
items = [(r, f) for r in json.load(open(scan)) for f in r["findings"] if f["code"].startswith(code) or code == "*"]
random.Random(seed).shuffle(items)
def lines_of(path, cell):
    if path.suffix == ".ipynb":
        nb = json.loads(path.read_text(errors="replace"))
        cells = nb.get("cells", [])
        src = cells[cell - 1].get("source", "")
        return ("".join(src) if isinstance(src, list) else src).splitlines()
    return path.read_text(errors="replace").splitlines()
for r, f in items[:n]:
    p = root / r["file"]
    print("=" * 100); print(r["file"], f"cell {f['cell']}" if f["cell"] else "", "line", f["line"]); print(f["code"], f["scope"], f["message"])
    try:
        L = lines_of(p, f["cell"])
        for i in range(max(0, f["line"] - 4), min(len(L), f["line"] + 2)):
            print(("->" if i + 1 == f["line"] else "  "), L[i][:160])
    except Exception as e:
        print("ctx error", e)
