"""Which rc-labelled findings survive in the final scan."""
import json, collections
L = json.load(open("/tmp/study/labels_rc.json"))
rows = [json.loads(l) for l in open("/tmp/study/precision_sample.jsonl")]
final = json.load(open("/tmp/study/scan_final.json"))
keys = set()
for r in final:
    for f in r["findings"]:
        keys.add((r["file"], f["code"], f["cell"], f["line"], f["scope"]))
idx = collections.Counter()
out = collections.defaultdict(lambda: collections.Counter())
for r in rows:
    k = r["stratum"]; lab = L[k][idx[k]]; idx[k] += 1
    alive = (r["file"], r["code"], r["cell"], r["line"], r["scope"]) in keys
    out[k][(lab, alive)] += 1
res = {}
for k, c in out.items():
    tp_kept = c[("T", True)]; tp_lost = c[("T", False)]
    fp_kept = c[("F", True)] + c[("M", True)]; fp_gone = c[("F", False)] + c[("M", False)]
    res[k] = dict(tp_kept=tp_kept, tp_lost=tp_lost, fp_kept=fp_kept, fp_removed=fp_gone,
                  precision_on_survivors=round(tp_kept / (tp_kept + fp_kept), 2) if tp_kept + fp_kept else None)
    print(f"{k:22s}", res[k])
json.dump(res, open("/tmp/study/final/rc_sample_after_fixes.json", "w"), indent=1)
