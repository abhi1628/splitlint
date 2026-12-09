"""Score Splitlint against Yang et al. (ASE'22) hand-labelled ground truth (100 GitHub notebooks)."""
import csv, json, sys, re
from pathlib import Path
gt_path, yang_path, sl_path = sys.argv[1:4]
PRE = {"SL101", "SL102", "SL301", "SL302"}
def cat(f):
    if f.get("category"):
        return {"preprocessing": "pre", "overlap": "overlap", "multi-test": "multi"}[f["category"]] if f.get("scope", "test") == "test" or True else None
    c = f["code"]
    if c in PRE: return "pre"
    if c in {"SL103", "SL104"}: return "overlap"
    if c == "SL201": return "multi" if "early stopping" in f["message"] else "overlap"
    return None
def key(p):  # GitHub-data/notebooks/2021-09-05/nb_1244.py -> 2021-09-05-nb_1244
    m = re.search(r"(\d{4}-\d\d-\d\d)[/-](nb_\d+)", p); return f"{m.group(1)}-{m.group(2)}"
gt = {}
for row in csv.reader(open(gt_path)):
    if row[0] == "nb": continue
    yes = lambda s: s.strip().upper().startswith("Y")
    gt[key(row[0])] = {"model": yes(row[1]), "pre": yes(row[2]), "overlap": yes(row[3]), "multi": yes(row[4]), "raw": row[1:5]}
yang = {}
for row in csv.DictReader(open(yang_path)):
    if row["msg"] != "Success!": yang[key(row["nb"])] = None; continue
    yang[key(row["nb"])] = {k: row[k] == "True" for k in ("pre", "overlap", "multi")}
sl = json.load(open(sl_path))
pred = {k: {"pre": False, "overlap": False, "multi": False} for k in gt}
errs = {}
for f in sl["findings"]:
    k = key(f["path"]); c = cat(f)
    if k in pred and c: pred[k][c] = True
for e in sl["errors"]:
    errs.setdefault(key(e), []).append(e)
def prf(tool, cats):
    out = {}
    for c in cats:
        tp = fp = fn = tn = fail = 0
        for k, g in gt.items():
            p = tool.get(k)
            if p is None:  # tool failed on notebook: counts as negative prediction
                fail += 1; p = {c: False}
            if p[c] and g[c]: tp += 1
            elif p[c]: fp += 1
            elif g[c]: fn += 1
            else: tn += 1
        prec = tp / (tp + fp) if tp + fp else float("nan"); rec = tp / (tp + fn) if tp + fn else float("nan")
        out[c] = dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=round(prec, 3), recall=round(rec, 3),
                      f1=round(2*prec*rec/(prec+rec), 3) if tp else 0.0, failed=fail)
    return out
res = {"splitlint": prf(pred, ["pre", "overlap", "multi"]), "yang_ase22": prf(yang, ["pre", "overlap", "multi"]),
       "positives": {c: sum(g[c] for g in gt.values()) for c in ["pre", "overlap", "multi"]},
       "notebooks": len(gt), "splitlint_files_with_parse_errors": len(errs)}
detail = [{"nb": k, "gt": gt[k]["raw"], "splitlint": pred[k], "yang": yang.get(k)} for k in sorted(gt)]
json.dump({"summary": res, "detail": detail}, open(sys.argv[4], "w"), indent=1)
print(json.dumps(res, indent=1))
