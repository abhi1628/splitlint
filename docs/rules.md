# Rules

Static rules used by `python -m splitlint check`. Each finding names the line of the
leaky call and the split it leaks across.

Silence a finding on one line with `# splitlint: ignore[SL101]` (or `# noqa: SL101`).
A bare `# splitlint: ignore` silences every rule on that line.

## SL101 preprocessing-before-split

A transformer that learns from the data (scaler, imputer, PCA, TF-IDF, discretiser,
target encoder) is fitted before the data is split, or fitted on the full data and
then applied to the test set.

```python
X = StandardScaler().fit_transform(X)  # SL101
X_train, X_test, y_train, y_test = train_test_split(X, y)
```

```python
X_train, X_test, y_train, y_test = train_test_split(X, y)
model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, y_train)
```

`LabelEncoder`, `OneHotEncoder`, `OrdinalEncoder`, `PolynomialFeatures` and other
transformers that learn only a set of categories, or nothing, are not reported.

## SL102 feature-selection-before-split

Features are chosen using the target before the split or before cross-validation. On
data with many features this alone can push a score on random labels far above chance
(see `examples/leaky/02_select_features_on_noise.py`).

```python
X_sel = SelectKBest(k=20).fit_transform(X, y)  # SL102
cross_val_score(LogisticRegression(), X_sel, y)
```

```python
cross_val_score(make_pipeline(SelectKBest(k=20), LogisticRegression()), X, y)
```

## SL103 resampling-before-split

Oversampling copies or interpolates minority rows. Done before the split, the copies
land on both sides and the test set grades the model on rows it has memorised. Covers
`fit_resample` (imbalanced-learn) and `sklearn.utils.resample`.

```python
X_res, y_res = SMOTE().fit_resample(X, y)  # SL103
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res)
```

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y)
X_res, y_res = SMOTE().fit_resample(X_train, y_train)
```

## SL104 model-fit-on-unsplit-data

A model is trained on the full dataset and then scored on test rows it has already
seen. Refitting on all data after evaluation, to ship the final model, is fine and is
not reported.

```python
X_train, X_test, y_train, y_test = train_test_split(X, y)
model = RandomForestClassifier().fit(X, y)  # SL104
model.score(X_test, y_test)
```

## SL201 fit-on-test-data

`fit`, `fit_transform` or `fit_resample` receives test data, directly, stacked with
training data, or as `eval_set` / `validation_data` for early stopping.

```python
X_test = scaler.fit_transform(X_test)  # SL201: use transform
model.fit(X_train, y_train, eval_set=[(X_test, y_test)])  # SL201
```

Test data is recognised from the second output of each `train_test_split` pair, the
test indices of `cv.split(...)`, and names containing `test` or `holdout`. Names
containing `val`, `valid`, `dev` or `cal` are treated as validation or calibration
sets, which may be used for fitting.

## SL301 global-statistic-before-split

A statistic of the whole dataset (`mean`, `median`, `std`, `var`, `min`, `max`,
`quantile`, `mode`) is used to rewrite the data before the split, or applied to a split
part afterwards.

```python
df["age"] = df["age"].fillna(df["age"].mean())  # SL301
X = (X - X.mean()) / X.std()  # SL301
```

Row-wise statistics (`axis=1`), statistics printed for exploration, and statistics used
only in a comparison such as a date cutoff are not reported.

## SL302 target-derived-feature

A feature is computed with `groupby` from the target column before the split. Each
row's own target is part of its group average.

```python
df["city_price"] = df.groupby("city")["price"].transform("mean")  # SL302
y = df["price"]
```

Use `sklearn.preprocessing.TargetEncoder` inside a pipeline. It cross-fits, so a row's
encoding never includes its own target.

## How the checker works

The checker reads each file's syntax tree and tracks, for every assignment, which
earlier values it was computed from. Splits (`train_test_split`, `cv.split`,
`cross_val_score` and similar, `GridSearchCV.fit`, and slicing into names such as
`train` and `test`) mark the data that flows into them. A fit or a statistic is
reported when it learns from that data before the split, or when the fitted object is
later applied to test data.

Limits worth knowing:

- Notebook cells are read in file order, not execution order.
- Calls into your own functions are not followed. A function that scales and splits in
  one body is checked; one that scales and returns, with the split elsewhere, is not.
- Branches and loop bodies are read once, top to bottom.
- Test data that is never split in the file and never named as test data cannot be
  recognised.
