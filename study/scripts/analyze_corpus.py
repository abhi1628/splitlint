"""Corpus statistics for the held-out GitLab projects.

analyze_corpus.py NEW_SCAN.json OLD_SCAN.json OUT_DIR
Excludes dev projects, vendored packages and test suites, and de-duplicates identical files.
Writes corpus_stats.json and precision_sample.jsonl (findings to hand-label).
"""

import collections
import hashlib
import json
import random
import re
import statistics
import sys
from pathlib import Path

new_path, old_path, out_dir = sys.argv[1:4]
ROOT = Path("/tmp/corpus/gitlab")
OUT = Path(out_dir)
dev = set(Path("/tmp/study/dev_projects.txt").read_text().split())
VENDORED = re.compile(r"(^|/)(site-packages|dist-packages|\.?venv|env|Lib|lib/python[\d.]+)/")
TESTS = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$")


def keep(rec):
    f = rec["file"]
    project, rel = f.split("/", 1)
    if project in dev:
        return False
    if VENDORED.search(rel) or TESTS.search(rel):
        return False
    # copies of scikit-learn / other libraries checked in as source
    if re.search(r"(^|/)sklearn/", rel) and not rel.endswith(".ipynb"):
        return False
    return True


def load(path):
    recs = [r for r in json.load(open(path)) if keep(r)]
    seen, out = set(), []
    for r in recs:
        h = hashlib.sha1((ROOT / r["file"]).read_bytes()).hexdigest()
        if h in seen:
            r["duplicate"] = True
        seen.add(h)
        out.append(r)
    return out


new = load(new_path)
old = {r["file"]: r for r in load(old_path)}
uniq = [r for r in new if not r.get("duplicate")]


def tally(records):
    files_with = [r for r in records if r["findings"]]
    by_code = collections.Counter()
    files_by_code = collections.defaultdict(set)
    projects_by_code = collections.defaultdict(set)
    by_cat = collections.Counter()
    files_by_cat = collections.defaultdict(set)
    for r in records:
        for f in r["findings"]:
            key = f["code"] + (" (validation)" if f.get("scope") == "validation" else "")
            by_code[key] += 1
            files_by_code[key].add(r["file"])
            projects_by_code[key].add(r["project"])
            if f.get("scope") != "validation":
                by_cat[f.get("category")] += 1
                files_by_cat[f.get("category")].add(r["file"])
    test_scope_files = {r["file"] for r in records for f in r["findings"] if f.get("scope", "test") == "test"}
    return {
        "files": len(records),
        "projects": len({r["project"] for r in records}),
        "notebooks": sum(r["kind"] == ".ipynb" for r in records),
        "eval_files": sum(r["eval"] for r in records),
        "eval_projects": len({r["project"] for r in records if r["eval"]}),
        "files_with_findings": len(files_with),
        "files_with_test_scope_findings": len(test_scope_files),
        "eval_files_with_test_scope_findings": len({r["file"] for r in records if r["eval"] and r["file"] in test_scope_files}),
        "projects_with_test_scope_findings": len({r["project"] for r in records if r["file"] in test_scope_files}),
        "findings": sum(len(r["findings"]) for r in records),
        "by_code": {k: {"findings": v, "files": len(files_by_code[k]), "projects": len(projects_by_code[k])} for k, v in sorted(by_code.items())},
        "by_category": {k: {"findings": v, "files": len(files_by_cat[k])} for k, v in by_cat.items()},
        "files_with_parse_errors": sum(1 for r in records if r.get("parse_errors")),
        "unreadable_files": sum(1 for r in records if r.get("unreadable")),
        "crashes": sum(1 for r in records if r.get("crash")),
        "seconds_median": statistics.median(r["seconds"] for r in records),
        "seconds_p95": sorted(r["seconds"] for r in records)[int(0.95 * len(records))],
        "seconds_max": max(r["seconds"] for r in records),
        "seconds_total": sum(r["seconds"] for r in records),
    }


old_uniq = [old[r["file"]] for r in uniq if r["file"] in old]
stats = {
    "listed_projects": 16003,
    "sampled_projects": 5000,
    "cloned_projects": sum(1 for p in ROOT.iterdir() if p.is_dir()),
    "dev_projects": len(dev),
    "all_files_incl_duplicates": len(new),
    "duplicates_removed": sum(1 for r in new if r.get("duplicate")),
    "v0.2.0": tally(uniq),
    "v0.1.0": tally(old_uniq),
}
# keyword that found each project
meta = {str(p["id"]): p for p in json.load(open("/tmp/study/gitlab_projects.json"))}
stats["years_last_activity"] = dict(
    sorted(collections.Counter((meta.get(r["project"], {}).get("last_activity") or "?")[:4] for r in uniq).items())
)
(OUT / "corpus_stats.json").write_text(json.dumps(stats, indent=1))
print(json.dumps({k: v for k, v in stats.items() if k not in {"v0.1.0"}}, indent=1))

# ---- precision sample: up to 25 findings per rule (validation scope separately), one per file
rng = random.Random(2026)
pool = collections.defaultdict(list)
for r in uniq:
    seen_codes = set()
    for f in r["findings"]:
        key = f["code"] + (" (validation)" if f.get("scope") == "validation" else "")
        if key in seen_codes:
            continue
        seen_codes.add(key)
        pool[key].append({"file": r["file"], **f})
with open(OUT / "precision_sample.jsonl", "w") as fh:
    for key in sorted(pool):
        items = pool[key]
        rng.shuffle(items)
        for item in items[:25]:
            fh.write(json.dumps({"stratum": key, **item}) + "\n")
print({k: min(25, len(v)) for k, v in pool.items()})
