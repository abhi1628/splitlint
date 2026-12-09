"""Build tables (markdown + CSV) and figures for the paper from the study outputs."""

import collections
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

S = Path("/tmp/study")
OUT = Path(S / "final")
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, TEXT, TEXT2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": TEXT2,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT2,
        "ytick.color": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    }
)

stats = json.load(open(OUT / "corpus_stats.json"))
new, old = stats["v0.2.0"], stats["v0.1.0"]
tables = []

# ---------------------------------------------------------------- Table: corpus
t = [
    "| | count |",
    "|---|---:|",
    f"| GitLab projects found by 45 ML keywords | {stats['listed_projects']:,} |",
    f"| Randomly sampled / cloned | {stats['sampled_projects']:,} / {stats['cloned_projects']:,} |",
    f"| Used for tuning the checker (excluded) | {stats['dev_projects']:,} |",
    f"| Held-out projects with ML code (sklearn, imblearn, xgboost, lightgbm, catboost) | {new['projects']:,} |",
    f"| ML files after removing vendored packages, test suites and {stats['duplicates_removed']:,} exact duplicates | {new['files']:,} |",
    f"| of which notebooks | {new['notebooks']:,} |",
    f"| Files that evaluate a model (split, CV or search call) | {new['eval_files']:,} in {new['eval_projects']:,} projects |",
]
tables.append(("Table 1. Corpus", "\n".join(t)))

# ---------------------------------------------------------------- Table: prevalence
rows = []
ev = new["eval_files"]
order = [
    "SL101", "SL101 (validation)", "SL102", "SL102 (validation)", "SL103", "SL103 (validation)", "SL104",
    "SL201", "SL202", "SL301", "SL301 (validation)", "SL302",
]
names = {
    "SL101": "preprocessing before split", "SL102": "feature selection before split",
    "SL103": "resampling before split", "SL104": "model fit on unsplit data", "SL201": "fit on test data",
    "SL202": "model selection on test", "SL301": "global statistic before split",
    "SL302": "target-derived feature",
}
t = ["| Rule | Name | Findings | Files | Projects | v0.1.0 files |", "|---|---|---:|---:|---:|---:|"]
for k in order:
    v = new["by_code"].get(k)
    if not v:
        continue
    o = old["by_code"].get(k, {}).get("files", "")
    t.append(f"| {k} | {names[k.split()[0]]} | {v['findings']} | {v['files']} | {v['projects']} | {o if o != '' else 'n/a'} |")
    rows.append((k, v["files"]))
t.append(
    f"| **Any test-affecting finding** | | | **{new['files_with_test_scope_findings']}** | "
    f"**{new['projects_with_test_scope_findings']}** | {old['files_with_test_scope_findings']} |"
)
tables.append(
    (
        "Table 2. Findings in the held-out corpus (v0.2.0). Of the "
        f"{ev:,} files that evaluate a model, {new['eval_files_with_test_scope_findings']} "
        f"({100 * new['eval_files_with_test_scope_findings'] / ev:.1f}%) have at least one finding "
        "that affects the test score. Rows marked (validation) affect only cross-validation "
        "or validation scores.",
        "\n".join(t),
    )
)

# figure: prevalence
fig, ax = plt.subplots(figsize=(6.2, 3.4))
labels = [f"{k.split()[0]}  {names[k.split()[0]]}" + (" (validation)" if "validation" in k else "") for k, _ in rows]
vals = [100 * n / ev for _, n in rows]
ypos = list(range(len(rows)))[::-1]
ax.barh(ypos, vals, color=BLUE, height=0.6)
for y, v, (_, n) in zip(ypos, vals, rows):
    ax.text(v + 0.15, y, f"{n}", va="center", fontsize=8, color=TEXT2)
ax.set_yticks(ypos, labels, fontsize=8)
ax.set_xlabel(f"% of the {ev:,} files that evaluate a model")
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(FIG / "fig2_prevalence.png", dpi=200)
fig.savefig(FIG / "fig2_prevalence.pdf")
plt.close(fig)

# ---------------------------------------------------------------- precision
rc_rows = [json.loads(line) for line in open(S / "precision_sample.jsonl")]
rc_lab = json.load(open(S / "labels_rc.json"))
fr_rows = [json.loads(line) for line in open(S / "fresh_sample.jsonl")]
fr_lab = json.load(open(S / "labels_fresh.json"))
persist = json.load(open(OUT / "rc_sample_after_fixes.json"))


def counts(lab):
    return lab.count("T"), lab.count("M"), len(lab)


t = [
    "| Rule | RC sample n | RC precision (strict) | Fixed FPs | Fresh sample n | Fresh TP | v0.2.0 precision (pooled) |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
prec_plot = []
for k in order + ["SL302"]:
    if k not in rc_lab or k in {r[0] for r in prec_plot}:
        continue
    tp, m, n = counts(rc_lab[k])
    p = persist.get(k, {})
    kept_tp = p.get("tp_kept", 0) + p.get("tp_lost", 0)  # lost ones were reclassified, not dropped
    kept_fp = p.get("fp_kept", 0)
    f = fr_lab.get(k, "")
    ftp = f.count("T")
    pooled = (kept_tp + ftp) / (kept_tp + kept_fp + len(f)) if kept_tp + kept_fp + len(f) else float("nan")
    t.append(
        f"| {k} | {n} | {tp / n:.2f}{' (' + format((tp + m) / n, '.2f') + ' incl. monitoring)' if m else ''} | "
        f"{p.get('fp_removed', 0)} | {len(f) or '-'} | {ftp if f else '-'} | {pooled:.2f} |"
    )
    prec_plot.append((k, tp / n, pooled, n, kept_tp + kept_fp + len(f)))
total_rc = sum(len(v) for k, v in rc_lab.items() if not k.startswith("_"))
total_fr = sum(len(v) for k, v in fr_lab.items() if not k.startswith("_"))

# corpus-weighted precision (by files flagged per rule)
w_num = w_den = 0
for k, _, pooled, _, _ in prec_plot:
    files = new["by_code"].get(k, {}).get("files", 0)
    w_num += pooled * files
    w_den += files
t.append(f"| **Weighted by files flagged** | {total_rc} | | | {total_fr} | | **{w_num / w_den:.2f}** |")
tables.append(
    (
        "Table 3. Precision from hand-labelled findings. RC = release candidate, labelled before "
        "the false-positive fixes. Pooled = RC findings that survive the fixes plus a fresh sample "
        "drawn from the frozen v0.2.0 scan (different files). Rows with no fresh sample rest only on "
        "survivors of the sample that guided the fixes, so they are optimistic. One annotator, not "
        "blinded to the tool output.",
        "\n".join(t),
    )
)

fig, ax = plt.subplots(figsize=(6.2, 3.2))
ypos = list(range(len(prec_plot)))[::-1]
for y, (k, a, b, n1, n2) in zip(ypos, prec_plot):
    ax.plot([a, b], [y, y], color=GRID, linewidth=2, zorder=1)
ax.scatter([a for _, a, _, _, _ in prec_plot], ypos, s=36, color=ORANGE, label="release candidate", zorder=2,
           edgecolors="white", linewidths=1)
ax.scatter([b for _, _, b, _, _ in prec_plot], ypos, s=36, color=BLUE, label="v0.2.0", zorder=3,
           edgecolors="white", linewidths=1)
ax.set_yticks(ypos, [f"{k} (n={n2})" for k, _, _, _, n2 in prec_plot], fontsize=8)
ax.set_xlim(0.3, 1.04)
ax.set_xlabel("precision (share of findings that are real leaks)")
ax.grid(axis="y", visible=False)
ax.legend(frameon=False, loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "fig3_precision.png", dpi=200)
fig.savefig(FIG / "fig3_precision.pdf")
plt.close(fig)

# ---------------------------------------------------------------- benchmark
b_old = json.load(open(S / "bench_v010_scored.json"))["summary"]
b_new = json.load(open(S / "bench_final_testscope_scored.json"))["summary"]
t = ["| Leak type (positives) | Splitlint v0.1.0 P / R / F1 | Splitlint v0.2.0 P / R / F1 | Yang et al. tool P / R / F1 |", "|---|---|---|---|"]
for c, label in (("pre", "preprocessing"), ("overlap", "overlap"), ("multi", "multi-test")):
    def f(d):
        return f"{d['precision']:.2f} / {d['recall']:.2f} / {d['f1']:.2f}"
    t.append(f"| {label} ({b_new['positives'][c]}) | {f(b_old['splitlint'][c])} | {f(b_new['splitlint'][c])} | {f(b_new['yang_ase22'][c])} |")
tables.append(
    (
        "Table 4. Notebook-level detection on the 100 GitHub notebooks hand-labelled by Yang et al. "
        "(ASE 2022). Splitlint never saw this set during development; v0.2.0 counts test-scope findings only. "
        "The Yang et al. column uses their published tool output (it failed on 6 notebooks, counted as negatives). "
        "Their labels were made by the same authors as their tool.",
        "\n".join(t),
    )
)

# ---------------------------------------------------------------- inflation
inf = json.load(open(OUT / "inflation_results.json"))
t = ["| Dataset | Leak (rule) | Metric | Seeds | Leaky: reported | Leaky: true | Optimism | Clean optimism |", "|---|---|---|---:|---:|---:|---:|---:|"]
plot = []
for e in inf:
    entries = [("", e["leaky"], e["clean"])] if "leaky" in e else [
        (" (F1)", e["leaky_f1"], e["clean_f1"]), (" (AP)", e["leaky_ap"], e["clean_ap"])
    ]
    for suffix, L, C in entries:
        t.append(
            f"| {e['dataset']} | {e['leak']} | {e['metric']}{suffix} | {e['seeds']} | {L['reported']['mean']:.3f} | "
            f"{L['true']['mean']:.3f} | {L['optimism']['mean']:+.3f} ± {L['optimism']['ci95']:.3f} | "
            f"{C['optimism']['mean']:+.3f} ± {C['optimism']['ci95']:.3f} |"
        )
        rule = e["leak"].split(" ")[0] if e["leak"].startswith("SL") else "future window, A103"
        plot.append((f"{e['dataset'].split(' (')[0]}{suffix}\n{rule}", L["optimism"], C["optimism"]))
tables.append(
    (
        "Table 5. Score inflation. A 25% holdout is set aside first; each workflow reports a score on its own "
        "split of the rest (reported) and is then scored on the untouched holdout (true). Optimism = reported − true "
        "(for MAE, true − reported), mean ± 95% CI over seeds.",
        "\n".join(t),
    )
)

fig, ax = plt.subplots(figsize=(6.2, 4.0))
ypos = list(range(len(plot)))[::-1]
off = 0.17
ax.axvline(0, color=TEXT2, linewidth=0.8)
ax.errorbar([L["mean"] for _, L, _ in plot], [y + off for y in ypos], xerr=[L["ci95"] for _, L, _ in plot],
            fmt="o", color=ORANGE, markersize=5, elinewidth=1.2, capsize=0, label="leaky workflow",
            markeredgecolor="white")
ax.errorbar([C["mean"] for _, _, C in plot], [y - off for y in ypos], xerr=[C["ci95"] for _, _, C in plot],
            fmt="o", color=BLUE, markersize=5, elinewidth=1.2, capsize=0, label="corrected workflow",
            markeredgecolor="white")
ax.set_yticks(ypos, [name for name, _, _ in plot], fontsize=7.5)
ax.set_xlabel("optimism: reported score minus score on an untouched holdout")
ax.grid(axis="y", visible=False)
ax.legend(frameon=False, loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "fig1_inflation.png", dpi=200)
fig.savefig(FIG / "fig1_inflation.pdf")
plt.close(fig)

md = "\n\n".join(f"**{cap}**\n\n{tab}" for cap, tab in tables)
(OUT / "tables.md").write_text(md + "\n")
print(md)
