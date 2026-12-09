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

The one-call functions `sklearn.preprocessing.scale`, `minmax_scale`, `robust_scale`,
`maxabs_scale`, `quantile_transform` and `power_transform` count as fits, and so does
a call to your own function when that function fits a transformer on its argument:

```python
def normalise(x):
    return MinMaxScaler().fit_transform(x)


X = normalise(X)  # SL101
X_train, X_test, y_train, y_test = train_test_split(X, y)
```

### Validation-scope findings

SL101, SL102, SL103 and SL301 are also reported when the test set is held out
correctly but a transformer is fitted on the whole training set, which is then
cross-validated or split again for validation:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y)
X_train = StandardScaler().fit_transform(X_train)  # SL101 (validation)
GridSearchCV(SVC(), grid).fit(X_train, y_train)
```

The test score is unaffected; the cross-validation scores used to choose `C` are not
clean. These findings say "validation scores are optimistic" and carry
`"scope": "validation"` in JSON output, so they can be filtered out.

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

Random undersampling (`RandomUnderSampler`, `resample(..., replace=False)`) is not
reported. It changes the class balance of the test set, which distorts the metric, but it
copies nothing across the split.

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

Also reported: a transformer or model fitted on a value that combines training and test
data (`pd.concat([train, test])`, `np.vstack([X_train, X_test])`) and later applied to
test data, and statistics of the test set used to rewrite the test set:

```python
X_test = X_test.fillna(X_test.mean())  # SL201: fill with the training mean
```

A model refitted on train and test together after evaluation is not reported unless it
is scored on the test set again. Encoders that learn only categories (`LabelEncoder`,
`OneHotEncoder`) are not reported when refitted on test data: that is an encoding bug
but not leakage.

Test data is recognised from the second output of each `train_test_split` pair, the
test indices of `cv.split(...)`, and names containing `test` or `holdout`. Names
containing `val`, `valid`, `dev` or `cal` are treated as validation or calibration
sets, which may be used for fitting.

## SL202 model-selection-on-test

A loop refits a model for each value of a hyperparameter and scores each fit on the
test set. Whichever value is then chosen, its test score is the best of many tries and
is optimistic. Yang et al. (2022) call this multi-test leakage.

```python
for k in range(1, 30):
    knn = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)  # SL202
    scores.append(knn.score(X_test, y_test))
```

```python
search = GridSearchCV(KNeighborsClassifier(), {"n_neighbors": range(1, 30)}, cv=5)
search.fit(X_train, y_train)
search.score(X_test, y_test)  # once, for the chosen k
```

Only loops in which the loop variable reaches the estimator's constructor (or
`set_params`) are reported. A loop that compares several different models on the test
set is not, because whether a winner is then picked is not visible in the code.
Early stopping on the test set (`eval_set`, `validation_data`) is the same kind of leak
and is reported as SL201.

## SL301 global-statistic-before-split

A statistic of the whole dataset (`mean`, `median`, `std`, `var`, `min`, `max`,
`quantile`, `mode`) is used to rewrite the data before the split, or applied to a split
part afterwards.

```python
df["age"] = df["age"].fillna(df["age"].mean())  # SL301
X = (X - X.mean()) / X.std()  # SL301
```

The NumPy forms `np.mean(x)`, `np.nanmedian(x)`, `np.percentile(x, q)` and similar are
recognised too. Only a statistic that is written into the data counts: a fill value
(`fillna`, `replace`, `clip`, `where`) or an operand of arithmetic with the data.

Row-wise statistics (`axis=1`), statistics printed for exploration, statistics used
only in a comparison such as a date cutoff, and statistics used to size or index
something (`pd.date_range(df.t.min(), df.t.max())`, `np.zeros(y.max() + 1)`) are not
reported. A function of your own that fills or rescales its argument with that
argument's statistics is treated like an imputer, so `test = clean(test)` is SL201.

## SL302 target-derived-feature

A feature is computed with `groupby` from the target column before the split. Each
row's own target is part of its group average.

```python
df["city_price"] = df.groupby("city")["price"].transform("mean")  # SL302
y = df["price"]
```

Use `sklearn.preprocessing.TargetEncoder` inside a pipeline. It cross-fits, so a row's
encoding never includes its own target.

## Categories

Every finding carries a `category` in JSON output, following the taxonomy of Yang et
al. (ASE 2022): `preprocessing` (SL101, SL102, SL301, SL302, and SL201 for
transformers and statistics), `overlap` (SL103, SL104, SL201 for models) and
`multi-test` (SL202, SL201 for early stopping on the test set).

## How the checker works

The checker reads each file's syntax tree and tracks, for every assignment, which
earlier values it was computed from. Splits (`train_test_split`, `cv.split`,
`cross_val_score` and similar, `GridSearchCV.fit`, and slicing into names such as
`train` and `test`) mark the data that flows into them. A fit or a statistic is
reported when it learns from that data before the split, or when the fitted object is
later applied to test data.

Limits worth knowing:

- Notebook cells are read in file order, not execution order.
- Calls into your own functions are summarised one level deep: a function that fits a
  transformer on its argument, or fills its argument with its own statistics, counts as
  a fit where it is called. A split hidden inside a function called from elsewhere is
  not seen, nor are functions passed as arguments (`df.apply(scale)`).
- Both branches of an `if` are read and their results joined. Loop bodies are read once.
- Test data that is never split in the file and never named as test data cannot be
  recognised.
