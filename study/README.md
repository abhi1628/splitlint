# Study: leakage in public ML code

Scripts, labels and results behind the "How well it works" numbers in the main README.
The paper draft that reports them is kept outside the repository.

## What is here

| Folder | Contents |
|---|---|
| `data/gitlab_sample.tsv` | the 5,000 randomly sampled GitLab projects (id, clone URL) |
| `data/corpus_commits.tsv` | the commit cloned for each of the 4,903 projects, and whether it was a development or held-out project |
| `data/dev_projects.txt` | the 822 projects used while fixing false positives; excluded from all results |
| `labels/` | hand labels: `labels_rc.json` (201 findings from the release candidate, sample in `precision_sample.jsonl`), `labels_fresh.json` (54 findings from frozen 0.2.0, sample in `fresh_sample.jsonl`) |
| `results/tables.md` | Tables 1-5 |
| `results/figures/` | inflation, prevalence and precision figures (PNG and PDF) |
| `results/scan_final.json.gz` | per-file results of 0.2.0 over the corpus |
| `results/*_scored.json` | scores on the Yang et al. benchmark |
| `results/inflation_results.json` | score-inflation experiments |
| `scripts/` | everything used to collect, scan, label and summarise |

Label strings in `labels_*.json` hold one letter per sampled finding, in sample order:
`T` real leak, `F` false positive, `M` test data used only to display the loss (counted as
false positive).

## Reproducing

The scripts were written for a scratch machine and use fixed paths under `/tmp`
(`/tmp/study`, `/tmp/corpus/gitlab`, `/tmp/data`). Copy `scripts/` and `data/` to
`/tmp/study`, or edit the paths at the top of each script.

```bash
# 1. list and sample projects (GitLab public API, no token needed), then clone .py/.ipynb only
python scripts/gitlab_list.py gitlab_projects.json   # sample of 5,000 (seed 0) is in data/
sh scripts/clone_all.sh                  # -> /tmp/corpus/gitlab/<id>

# 2. scan and summarise
python scripts/scan_corpus.py /path/to/splitlint /tmp/corpus/gitlab scan_final.json
python scripts/analyze_corpus.py scan_final.json scan_v010.json final/

# 3. benchmark (Yang et al. evaluation materials, ASE 2022)
python -m splitlint check --format json sample_notebooks/ > bench_final.json
python scripts/bench_score.py ground-truth.csv analysis-result.csv bench_final.json bench_final_scored.json

# 4. score inflation (needs pandas, scikit-learn, imbalanced-learn, matplotlib)
OMP_NUM_THREADS=2 python scripts/inflation.py /tmp/data

# 5. tables and figures
python scripts/make_results.py
```

Data for step 4: Titanic, Pima Indians diabetes (no header), IBM Telco churn, Kaggle
credit-card fraud and Melbourne daily minimum temperatures, saved as `titanic.csv`,
`pima.csv`, `telco.csv`, `creditcard.csv` and `temps.csv`. Iris comes with scikit-learn.

## Limits

One annotator labelled every finding and was not blinded to the tool; two colleagues
reviewed the labels and agreed with all of them, which is weaker than independent labelling. Precision for rules
without a fresh sample (SL102, SL103, SL301, SL302) rests on the sample that guided the
fixes and is optimistic. The corpus is GitLab only, found by keyword search. Recall on the
corpus was not measured.
