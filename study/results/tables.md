**Table 1. Corpus**

| | count |
|---|---:|
| GitLab projects found by 45 ML keywords | 16,003 |
| Randomly sampled / cloned | 5,000 / 4,903 |
| Used for tuning the checker (excluded) | 822 |
| Held-out projects with ML code (sklearn, imblearn, xgboost, lightgbm, catboost) | 1,204 |
| ML files after removing vendored packages, test suites and 2,034 exact duplicates | 6,883 |
| of which notebooks | 2,250 |
| Files that evaluate a model (split, CV or search call) | 3,204 in 908 projects |

**Table 2. Findings in the held-out corpus (v0.2.0). Of the 3,204 files that evaluate a model, 579 (18.1%) have at least one finding that affects the test score. Rows marked (validation) affect only cross-validation or validation scores.**

| Rule | Name | Findings | Files | Projects | v0.1.0 files |
|---|---|---:|---:|---:|---:|
| SL101 | preprocessing before split | 424 | 302 | 167 | 305 |
| SL101 (validation) | preprocessing before split | 228 | 134 | 84 | n/a |
| SL102 | feature selection before split | 8 | 7 | 6 | 6 |
| SL102 (validation) | feature selection before split | 5 | 3 | 2 | n/a |
| SL103 | resampling before split | 24 | 20 | 11 | 21 |
| SL103 (validation) | resampling before split | 16 | 12 | 11 | n/a |
| SL104 | model fit on unsplit data | 45 | 33 | 24 | 53 |
| SL201 | fit on test data | 233 | 175 | 123 | 225 |
| SL202 | model selection on test | 139 | 97 | 62 | n/a |
| SL301 | global statistic before split | 217 | 119 | 83 | 129 |
| SL301 (validation) | global statistic before split | 3 | 3 | 3 | n/a |
| SL302 | target-derived feature | 4 | 2 | 2 | 2 |
| **Any test-affecting finding** | | | **659** | **341** | 643 |

**Table 3. Precision from hand-labelled findings. RC = release candidate, labelled before the false-positive fixes. Pooled = RC findings that survive the fixes plus a fresh sample drawn from the frozen v0.2.0 scan (different files). Rows with no fresh sample rest only on survivors of the sample that guided the fixes, so they are optimistic. One annotator, not blinded to the tool output.**

| Rule | RC sample n | RC precision (strict) | Fixed FPs | Fresh sample n | Fresh TP | v0.2.0 precision (pooled) |
|---|---:|---:|---:|---:|---:|---:|
| SL101 | 25 | 0.84 | 0 | 15 | 14 | 0.88 |
| SL101 (validation) | 25 | 1.00 | 0 | - | - | 1.00 |
| SL102 | 7 | 1.00 | 0 | - | - | 1.00 |
| SL102 (validation) | 3 | 1.00 | 0 | - | - | 1.00 |
| SL103 | 22 | 0.73 | 6 | - | - | 1.00 |
| SL103 (validation) | 14 | 0.86 | 2 | - | - | 1.00 |
| SL104 | 25 | 0.40 | 13 | 9 | 8 | 0.86 |
| SL201 | 25 | 0.52 (0.76 incl. monitoring) | 10 | 15 | 13 | 0.87 |
| SL202 | 25 | 0.64 | 3 | 15 | 11 | 0.73 |
| SL301 | 25 | 0.92 | 0 | - | - | 0.92 |
| SL301 (validation) | 3 | 0.67 | 0 | - | - | 0.67 |
| SL302 | 2 | 0.50 | 0 | - | - | 0.50 |
| **Weighted by files flagged** | 201 | | | 54 | | **0.89** |

**Table 4. Notebook-level detection on the 100 GitHub notebooks hand-labelled by Yang et al. (ASE 2022). Splitlint never saw this set during development; v0.2.0 counts test-scope findings only. The Yang et al. column uses their published tool output (it failed on 6 notebooks, counted as negatives). Their labels were made by the same authors as their tool.**

| Leak type (positives) | Splitlint v0.1.0 P / R / F1 | Splitlint v0.2.0 P / R / F1 | Yang et al. tool P / R / F1 |
|---|---|---|---|
| preprocessing (20) | 0.81 / 0.65 / 0.72 | 0.80 / 0.80 / 0.80 | 1.00 / 0.75 / 0.86 |
| overlap (8) | 0.62 / 0.62 / 0.62 | 1.00 / 0.75 / 0.86 | 1.00 / 0.88 / 0.93 |
| multi-test (32) | 0.44 / 0.12 / 0.20 | 0.50 / 0.09 / 0.16 | 0.95 / 0.56 / 0.71 |

**Table 5. Score inflation. A 25% holdout is set aside first; each workflow reports a score on its own split of the rest (reported) and is then scored on the untouched holdout (true). Optimism = reported − true (for MAE, true − reported), mean ± 95% CI over seeds.**

| Dataset | Leak (rule) | Metric | Seeds | Leaky: reported | Leaky: true | Optimism | Clean optimism |
|---|---|---|---:|---:|---:|---:|---:|
| Iris | SL101 scaler before split | accuracy | 30 | 0.960 | 0.946 | +0.014 ± 0.023 | +0.013 ± 0.023 |
| Pima diabetes | SL101 scaler before split | accuracy | 30 | 0.770 | 0.766 | +0.004 ± 0.012 | +0.004 ± 0.012 |
| Pima diabetes | SL301+SL101 mean imputation and scaling before split | ROC AUC | 30 | 0.838 | 0.835 | +0.003 ± 0.013 | +0.003 ± 0.013 |
| Titanic | SL302 target encoding of Ticket before split | ROC AUC | 30 | 0.998 | 0.771 | +0.227 ± 0.013 | +0.015 ± 0.021 |
| Telco churn | SL101 scaler before split | accuracy | 30 | 0.805 | 0.803 | +0.002 ± 0.005 | +0.002 ± 0.005 |
| Telco churn | SL202 k of k-NN chosen on the test set | accuracy | 15 | 0.793 | 0.786 | +0.007 ± 0.007 | +0.001 ± 0.008 |
| Pima diabetes | SL202 k of k-NN chosen on the test set | accuracy | 30 | 0.772 | 0.741 | +0.031 ± 0.014 | +0.002 ± 0.013 |
| Random noise (2,000 features) | SL102 feature selection before CV | accuracy | 30 | 0.767 | 0.507 | +0.260 ± 0.012 | -0.024 ± 0.016 |
| Credit card fraud | SL103 SMOTE before split | minority F1 / avg. precision (F1) | 5 | 1.000 | 0.784 | +0.216 ± 0.052 | -0.003 ± 0.024 |
| Credit card fraud | SL103 SMOTE before split | minority F1 / avg. precision (AP) | 5 | 1.000 | 0.805 | +0.195 ± 0.048 | -0.051 ± 0.043 |
| Daily min. temperatures (Melbourne) | centred rolling mean as a feature + random split (audit A103) | MAE (lower is better) | 5 | 1.568 | 1.987 | +0.419 ± 0.059 | -0.013 ± 0.006 |
