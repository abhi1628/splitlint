"""Dev set: Yang et al. unit-test inputs, file-level expected labels (pre / overlap)."""
import json, re, subprocess, sys
from pathlib import Path
Y = Path("/tmp/yang/tests"); SL = sys.argv[1]
exp = {}
for kind, f in (("pre", "test_preprocessing.py"), ("overlap", "test_overlap.py")):
    for m in re.finditer(r'template\("([^"]+)",\s*(\[[^\]]*\])', (Y / f).read_text()):
        exp.setdefault(m.group(1), {})[kind] = m.group(2).strip() != "[]"
out = subprocess.run([sys.executable, "-W", "ignore", "-m", "splitlint", "check", "--format", "json",
                      *[str(Y / "inputs" / n) for n in exp if (Y / "inputs" / n).exists()]],
                     cwd=SL, capture_output=True, text=True)
d = json.loads(out.stdout)
got = {}
for f in d["findings"]:
    n = Path(f["path"]).name
    c = {"preprocessing": "pre", "overlap": "overlap"}.get(f.get("category"), "pre" if f["code"] in {"SL101", "SL102", "SL301", "SL302"} else "overlap" if f["code"] in {"SL103", "SL104"} else None)
    if c: got.setdefault(n, set()).add(c)
tp = fp = fn = tn = 0
for n, e in sorted(exp.items()):
    if not (Y / "inputs" / n).exists(): print("missing", n); continue
    for k, v in e.items():
        g = k in got.get(n, set())
        tag = "TP" if g and v else "FP" if g else "FN" if v else "TN"
        tp += tag == "TP"; fp += tag == "FP"; fn += tag == "FN"; tn += tag == "TN"
        if tag in ("FP", "FN"): print(tag, k, n)
print(dict(tp=tp, fp=fp, fn=fn, tn=tn), "errors:", d["errors"])
