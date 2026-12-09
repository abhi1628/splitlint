"""Run one Splitlint checkout over the corpus, file by file, recording findings, parse errors,
crashes and time. Usage: scan_corpus.py SPLITLINT_DIR CORPUS_DIR OUT.json"""

import json
import re
import sys
import time
import traceback
from pathlib import Path

sl_dir, corpus, out = sys.argv[1:4]
sys.path.insert(0, sl_dir)
from splitlint.analyzer import analyze_blocks  # noqa: E402
from splitlint.source import discover, load  # noqa: E402

ML = re.compile(r"\b(sklearn|imblearn|xgboost|lightgbm|catboost)\b")
EVAL = re.compile(
    r"train_test_split|cross_val_score|cross_validate|KFold|ShuffleSplit|GridSearchCV|RandomizedSearchCV"
)

records = []
root = Path(corpus)
for project in sorted(p for p in root.iterdir() if p.is_dir()):
    for path in discover([project]):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not ML.search(text):
            continue
        rec = {
            "project": project.name,
            "file": str(path.relative_to(root)),
            "kind": path.suffix,
            "eval": bool(EVAL.search(text)),
        }
        t = time.perf_counter()
        try:
            blocks = load(path)
            findings = analyze_blocks(blocks)
            rec["blocks"] = len(blocks)
            rec["parse_errors"] = sum(1 for b in blocks if b.error)
            rec["unreadable"] = len(blocks) == 1 and blocks[0].tree is None
            rec["findings"] = [
                {
                    "code": f.code,
                    "cell": f.block.cell,
                    "line": f.line,
                    "message": f.message,
                    "category": getattr(f, "category", None),
                    "scope": getattr(f, "scope", "test"),
                }
                for f in findings
            ]
        except Exception as exc:  # a crash is a result too
            rec["crash"] = f"{type(exc).__name__}: {exc}"
            rec["trace"] = traceback.format_exc()[-1500:]
            rec["findings"] = []
        rec["seconds"] = round(time.perf_counter() - t, 4)
        records.append(rec)
Path(out).write_text(json.dumps(records))
print(len(records), "ML files;", sum(1 for r in records if r.get("crash")), "crashes")
