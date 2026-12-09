# Changes

## 0.2.0

Found by running the checker over public code (see `study/`).

New

- SL202 model-selection-on-test: a loop that refits a model for each hyperparameter value
  and scores each fit on the test set.
- Validation-scope findings: a transformer, selector or resampler fitted on the whole
  training set before cross-validation or a validation split. Reported with the same codes
  and `"scope": "validation"` in JSON.
- JSON output has `category` (preprocessing, overlap, multi-test) and `scope` fields.
- Statistics of the test set used to rewrite the test set (`X_test.fillna(X_test.mean())`)
  are reported as SL201.
- Data that combines training and test rows (`pd.concat([train, test])`, `np.vstack`)
  is tracked: transformers fitted on it are SL201, models fitted on it and scored on the
  same test rows are SL104.

Better detection

- NumPy statistics (`np.mean(x)`, `np.nanmedian(x)`, `np.percentile(x, q)`).
- `sklearn.preprocessing.scale`, `minmax_scale` and the other one-call scalers.
- Your own functions that fit a transformer on their argument, or fill their argument
  with its own statistics, count as fits where they are called.
- Both branches of an `if`/`else` are read and joined.
- `for fold, (tr, te) in enumerate(cv.split(X))` and `self.kfold.split(X)`.
- Notebook cells with leading indentation are dedented instead of skipped.

Fewer false alarms

- Test data passed to `fit` only to watch the loss is not reported. Early stopping
  (`early_stopping_rounds`, `callbacks`, `n_iter_no_change`, on the call or the
  constructor) still is.
- A model refitted on all training data and used to predict a separate test file (the
  usual Kaggle submission step) is not SL104.
- An estimator refitted on the training part after an earlier full-data fit is not SL104.
- Loops that compare different models on the test set, and loops over cross-validation
  folds, are not SL202.
- `LabelEncoder`, `OneHotEncoder`, `Normalizer` and other stateless transformers refitted
  on test data are not reported.
- `RandomUnderSampler` and `resample(..., replace=False)` are not SL103: they copy nothing.
- Statistics that only size or index something (`np.zeros(y.max() + 1)`,
  `pd.date_range(df.t.min(), df.t.max())`) are not SL301.
- `saved["X_test"]` is not mistaken for a row split.
- Names containing `validate` are validation data, not test data.
- Directories named `site-packages` and `dist-packages` are skipped.
- Invalid escape sequences in checked code no longer print `SyntaxWarning`s.

## 0.1.0

First release: rules SL101-SL104, SL201, SL301, SL302 and the train/test `audit`.
