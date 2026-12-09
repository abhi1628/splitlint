# Splitlint

[![CI](https://github.com/abhi1628/splitlint/actions/workflows/ci.yml/badge.svg)](https://github.com/abhi1628/splitlint/actions/workflows/ci.yml)
[![DOI](https://img.shields.io/badge/DOI-10.6084%2Fm9.figshare.35261230-blue)](https://doi.org/10.6084/m9.figshare.35261230)

Splitlint finds data leakage in machine learning projects: places where information
from the test set reaches the model during training, so the reported score is better
than the model will be on new data.

It has two parts:

- `check` reads Python scripts and Jupyter notebooks and reports leaky code, such as a
  scaler fitted before `train_test_split` or early stopping on the test set. It uses
  only the standard library and runs nothing.
- `audit` compares a train file with a test file and reports leaks in the data itself:
  shared rows, shared customers, test rows older than training rows, and columns that
  give the answer away.

## Why it matters

Each script in `examples/leaky` has a corrected twin in `examples/clean`. Same data,
same model:

```
example                          metric                                    leaky  clean     gap
01 scale before split            test accuracy                             0.977  0.977  +0.000
02 select features on noise      cross-validated accuracy on random data   0.795  0.510  +0.285
03 oversample before split       minority-class F1                         0.995  0.247  +0.748
04 fit on test                   test accuracy                             0.935  0.935  +0.000
05 impute with global stats      test R2                                   0.371  0.371  +0.000
06 target encoding               test R2                                   0.533  0.389  +0.144
```

Example 02 scores 80% on random labels. Example 03 reports an F1 of 0.995 for a model
whose real F1 is 0.25. Some leaks (01, 04, 05) happen not to move the score on these
datasets, but the evaluation is still invalid: on smaller data or a shifted test set
they can. Leakage of this kind is a documented cause of irreproducible results in
published ML research ([Kapoor and Narayanan, 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/)).

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/abhi1628/splitlint.git
cd splitlint
pip install -r requirements.txt
python -m splitlint check examples/leaky
```

```
examples/leaky/01_scale_before_split.py:14: SL101 StandardScaler.fit_transform() learns from data before the split (train_test_split, line 15).
    fix: Split first and fit the transformer on the training part only, or put it in a Pipeline so cross-validation refits it per fold.
examples/leaky/02_select_features_on_noise.py:18: SL102 SelectKBest.fit_transform() learns from data before cross-validation (cross_val_score, line 20).
    fix: Do feature selection inside a Pipeline, after the split.
examples/leaky/03_oversample_before_split.py:19: SL103 resample() learns from data before the split (train_test_split, line 23).
    fix: Resample the training part only. With imbalanced-learn, use its Pipeline.
examples/leaky/04_fit_on_test.py:19: SL201 StandardScaler.fit_transform() is fitted on test data (X_test).
    fix: Fit on training data only and use transform or predict on the test set. Hold out a separate validation set for early stopping.
...
8 findings in 6 files.
```

The full output is in [examples/outputs/check_leaky.txt](examples/outputs/check_leaky.txt).
The clean examples report nothing.

## Checking code

```bash
python -m splitlint check train.py notebooks/          # files or directories
python -m splitlint check . --exclude "tests/*"
python -m splitlint check . --select SL1,SL201         # only some rules
python -m splitlint check . --format json              # or github, for CI annotations
python -m splitlint rules                              # list the rules
```

| Code  | Rule                           | Example                                              |
|-------|--------------------------------|------------------------------------------------------|
| SL101 | preprocessing-before-split     | `StandardScaler().fit_transform(X)`, then split      |
| SL102 | feature-selection-before-split | `SelectKBest().fit_transform(X, y)`, then CV         |
| SL103 | resampling-before-split        | `SMOTE().fit_resample(X, y)`, then split             |
| SL104 | model-fit-on-unsplit-data      | `model.fit(X, y)`, then `model.score(X_test, ...)`   |
| SL201 | fit-on-test-data               | `scaler.fit_transform(X_test)`, early stopping on `(X_test, y_test)` |
| SL202 | model-selection-on-test        | `for k in ...: KNN(k).fit(X_train, y_train).score(X_test, y_test)` |
| SL301 | global-statistic-before-split  | `df.fillna(df.mean())`, `(X - X.mean()) / X.std()`  |
| SL302 | target-derived-feature         | `df.groupby("city")["price"].transform("mean")`     |

Each rule, with a fixed version of the code, is described in [docs/rules.md](docs/rules.md),
along with how the checker works and what it cannot see.

Some findings say "validation scores are optimistic". The test set was held out
correctly, but a transformer was fitted on the whole training set before
cross-validation, so the scores used to pick a model are slightly inflated. JSON output
marks these with `"scope": "validation"` and gives every finding a `category`
(`preprocessing`, `overlap` or `multi-test`, after Yang et al., 2022).

Notebook findings point at the cell, counting markdown cells, as Jupyter and VS Code do:

```
examples/notebooks/leaky_workflow.ipynb:cell 9:2: SL101 StandardScaler.fit_transform() learns from data before the split (train_test_split, cell 9, line 4).
```

To accept a finding, add `# splitlint: ignore[SL101]` to the line. The exit code is 1
when there are findings, 0 when there are none, and 2 when no file could be read.

## Auditing a split

```bash
python -m splitlint audit examples/data/churn_train_random.csv examples/data/churn_test_random.csv \
    --target churned --group customer_id --time snapshot_date
```

```
Audit of churn_train_random.csv (2,892 rows) and churn_test_random.csv (965 rows), target 'churned' (binary classification)

A101  duplicate rows             WARN  18 test rows (1.9%) have identical features in train
      Drop duplicates before splitting. Identifier columns are ignored in this comparison.
A102  group overlap              WARN  612 'customer_id' values are in both sets, covering 793 test rows (82.2%)
      Use GroupShuffleSplit or GroupKFold so each group lands on one side.
A103  time overlap               WARN  965 test rows (100.0%) are older than the newest train row (2025-06-10)
      For forecasting, split by time: train on the past, test on the future.
A104  identifier columns         WARN  record_id
      record_id: 100% unique values
      Identifiers can encode row order or time. Drop them unless they are real features.
A105  single-feature power       WARN  cancellation_fee_charged
      cancellation_fee_charged: AUC 0.988 using this column alone
      A single column this predictive is often computed from the target or recorded after it.

Leakage impact: test AUC 0.993 with all features, 0.750 without cancellation_fee_charged, record_id (difference +0.243).
5 warnings.
```

| Code | Check                 | What it looks for                                                      |
|------|-----------------------|------------------------------------------------------------------------|
| A101 | duplicate rows        | test rows whose features also appear in train                          |
| A102 | group overlap         | values of `--group` (customer, patient, session) on both sides          |
| A103 | time overlap          | test rows older than the newest training row, using `--time`           |
| A104 | identifier columns    | near-unique integer or text columns, or columns named like ids         |
| A105 | single-feature power  | a shallow tree on one column alone reaching AUC or R2 of `--threshold` (0.95) |

When A104 or A105 flag columns, the audit trains a gradient boosting model with and
without them and reports the difference in test score as the leakage impact. The
corrected split of the same data,
[examples/outputs/audit_clean_split.txt](examples/outputs/audit_clean_split.txt),
passes every check.

The audit can also be called from Python with `from splitlint.audit import audit`.

## Examples

```
examples/
  leaky/            six scripts, one leak each
  clean/            the same six, fixed
  notebooks/        a leaky and a clean churn model, with outputs
  audit/            make_churn_data.py, which builds the churn data with planted leaks
  data/             the generated churn data
  outputs/          output of every command shown in this README
  compare_scores.py runs each leaky and clean pair and prints the table above
```

The notebooks show both tools on one project. `leaky_workflow.ipynb` reports a test AUC
of 0.993. `check` finds the mean imputation and the scaler fitted before the split.
`audit`, run on a random split of the same data (the `churn_*_random.csv` files), finds
the leaky columns, the duplicates and the customers on both sides.
`clean_workflow.ipynb` fixes all of them and gets 0.766.

## How well it works

The [study/](study/) folder holds an evaluation on public code, with every script and
result needed to rerun it:

- **Real code.** On 3,204 machine-learning files from 1,204 randomly sampled public GitLab
  projects (never used while building the checker), 579 (18.1%) have at least one leak
  that affects the reported test score. In a hand-checked sample, about 9 in 10 findings
  are real leaks (per rule: 0.73 to 1.00; see the study for sample sizes).
- **Benchmark.** On 100 GitHub notebooks hand-labelled by Yang et al. (ASE 2022),
  preprocessing leaks are found with precision 0.80 and recall 0.80 (v0.1.0: 0.81 and
  0.65), and overlap leaks with 1.00 and 0.75. Multi-test leakage (reusing the test set
  many times) is mostly out of scope: recall 0.09.
- **Impact.** On public datasets, the leaks that are rare in practice are the ones that
  move scores: SMOTE before the split (credit card fraud, +0.22 minority F1), target
  encoding before the split (Titanic, +0.23 AUC), feature selection before
  cross-validation (+0.26 accuracy on random labels). A scaler fitted before the split
  changed scores by less than 0.01 on Iris, Pima diabetes and Telco churn.

## Using it in CI

The checker needs no third-party packages, so a workflow step can run it straight from
a checkout. With `--format github`, findings appear as annotations on the pull request.

```yaml
- uses: actions/checkout@v4
  with:
    repository: abhi1628/splitlint
    path: .splitlint
- run: python -m splitlint check src notebooks --format github
  env:
    PYTHONPATH: .splitlint
```

## Development

```bash
pip install -r requirements-dev.txt
pytest
ruff check . && ruff format --check .
```

The test suite runs every rule against small leaky and clean snippets and checks that
each example is reported exactly as listed in `tests/test_examples.py`.

## Background

- S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science", *Patterns*, 2023.
- C. Yang et al., "Data Leakage in Notebooks: Static Detection and Better Processes", *ASE*, 2022.
- S. Kaufman et al., "Leakage in Data Mining: Formulation, Detection, and Avoidance", *ACM TKDD*, 2012.

## Citing

If you use Splitlint in research, please cite the archived release:

> A. Singh. *Splitlint 0.2.0: a train/test leakage checker for Python and Jupyter*.
> Figshare, 2026. https://doi.org/10.6084/m9.figshare.35261230

GitHub's "Cite this repository" button gives the same entry from
[CITATION.cff](CITATION.cff).

## License

MIT. See [LICENSE](LICENSE).
