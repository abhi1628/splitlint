import pytest

from tests.helpers import codes, lint

# Each case is (snippet, expected list of (code, line)).
LEAKY = {
    "scaler before split": (
        """
        X = StandardScaler().fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        """,
        [("SL101", 2)],
    ),
    "named scaler fitted then split": (
        """
        scaler = MinMaxScaler()
        scaler.fit(X)
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        X_test = scaler.transform(X_test)
        """,
        [("SL101", 3)],
    ),
    "scaler fitted on full data after split": (
        """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        scaler = StandardScaler().fit(X)
        X_test_s = scaler.transform(X_test)
        """,
        [("SL101", 3)],
    ),
    "imputer before cross validation": (
        """
        X = SimpleImputer().fit_transform(X)
        scores = cross_val_score(model, X, y, cv=5)
        """,
        [("SL101", 2)],
    ),
    "pca before kfold loop": (
        """
        X = PCA(10).fit_transform(X)
        for train_idx, test_idx in KFold(5).split(X):
            pass
        """,
        [("SL101", 2)],
    ),
    "vectorizer before split": (
        """
        vec = TfidfVectorizer()
        X = vec.fit_transform(texts)
        X_train, X_test, y_train, y_test = train_test_split(X, labels)
        """,
        [("SL101", 3)],
    ),
    "feature selection before cv": (
        """
        X_new = SelectKBest(k=10).fit_transform(X, y)
        cross_val_score(LogisticRegression(), X_new, y)
        """,
        [("SL102", 2)],
    ),
    "rfe before grid search": (
        """
        rfe = RFE(LogisticRegression(), n_features_to_select=5)
        X = rfe.fit_transform(X, y)
        grid = GridSearchCV(SVC(), {"C": [1, 10]})
        grid.fit(X, y)
        """,
        [("SL102", 3)],
    ),
    "smote before split": (
        """
        X_res, y_res = SMOTE().fit_resample(X, y)
        X_train, X_test, y_train, y_test = train_test_split(X_res, y_res)
        """,
        [("SL103", 2)],
    ),
    "sklearn resample before split": (
        """
        X_up, y_up = resample(X, y, n_samples=1000)
        X_train, X_test, y_train, y_test = train_test_split(X_up, y_up)
        """,
        [("SL103", 2)],
    ),
    "model fitted on everything then scored on test": (
        """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        model = RandomForestClassifier().fit(X, y)
        print(model.score(X_test, y_test))
        """,
        [("SL104", 3)],
    ),
    "fit_transform on test": (
        """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        sc = StandardScaler()
        X_train = sc.fit_transform(X_train)
        X_test = sc.fit_transform(X_test)
        """,
        [("SL201", 5)],
    ),
    "fit on train and test stacked": (
        """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        pca = PCA().fit(np.vstack([X_train, X_test]))
        """,
        [("SL201", 3)],
    ),
    "early stopping on test set": (
        """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=20)
        """,
        [("SL201", 3)],
    ),
    "keras validation_data is test": (
        """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test), callbacks=[stop])
        """,
        [("SL201", 3)],
    ),
    "fit on test fold in cv loop": (
        """
        for tr, te in StratifiedKFold(5).split(X, y):
            model.fit(X[te], y[te])
        """,
        [("SL201", 3)],
    ),
    "test data loaded from file": (
        """
        df_test = pd.read_csv("test.csv")
        encoder = TargetEncoder().fit(df_test[cols], df_test["y"])
        """,
        [("SL201", 3)],
    ),
    "fillna with global mean": (
        """
        df = pd.read_csv("data.csv")
        df["age"] = df["age"].fillna(df["age"].mean())
        X_train, X_test, y_train, y_test = train_test_split(df.drop(columns="y"), df["y"])
        """,
        [("SL301", 3)],
    ),
    "inplace fillna with median": (
        """
        df = load()
        df.fillna(df.median(), inplace=True)
        train, test = train_test_split(df)
        """,
        [("SL301", 3)],
    ),
    "manual standardisation": (
        """
        X = (X - X.mean()) / X.std()
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        """,
        [("SL301", 2)],
    ),
    "statistic stored first": (
        """
        means = df.mean()
        df = df.fillna(means)
        train_df, test_df = train_test_split(df)
        """,
        [("SL301", 3)],
    ),
    "global mean applied after split": (
        """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        X_test = X_test.fillna(X.mean())
        """,
        [("SL301", 3)],
    ),
    "manual slicing split": (
        """
        df = (df - df.min()) / (df.max() - df.min())
        train = df.iloc[:800]
        test = df.iloc[800:]
        """,
        [("SL301", 2)],
    ),
    "target mean encoding": (
        """
        df["city_price"] = df.groupby("city")["price"].transform("mean")
        y = df["price"]
        X = df.drop(columns="price")
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        """,
        [("SL302", 2)],
    ),
    "target encoding with map": (
        """
        y = df.pop("churn")
        rates = df.assign(churn=y).groupby("plan")["churn"].mean()
        df["plan_rate"] = df["plan"].map(df.assign(churn=y).groupby("plan")["churn"].mean())
        X_train, X_test, y_train, y_test = train_test_split(df, y)
        """,
        [("SL302", 4)],
    ),
    "inside a function": (
        """
        def prepare(X, y):
            X = StandardScaler().fit_transform(X)
            return train_test_split(X, y)
        """,
        [("SL101", 3)],
    ),
    "numpy mean used to fill before split": (
        """
        df["Fare"] = df["Fare"].fillna(np.mean(df["Fare"]))
        X_train, X_test, y_train, y_test = train_test_split(df, y)
        """,
        [("SL301", 2)],
    ),
    "global numpy statistic applied to training part": (
        """
        X_train, X_test, y_train, y_test = train_test_split(df, y)
        X_train["Fare"] = X_train["Fare"].fillna(np.median(df["Fare"]))
        """,
        [("SL301", 3)],
    ),
    "test set filled with its own mean": (
        """
        X_train, X_test, y_train, y_test = train_test_split(df, y)
        X_train = X_train.fillna(X_train.mean())
        X_test = X_test.fillna(X_test.mean())
        model.fit(X_train, y_train).score(X_test, y_test)
        """,
        [("SL201", 4)],
    ),
    "sklearn scale function before split": (
        """
        X = preprocessing.scale(X)
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        """,
        [("SL101", 2)],
    ),
    "train and test concatenated then imputed": (
        """
        train = pd.read_csv("train.csv")
        test = pd.read_csv("test.csv")
        all_data = pd.concat([train, test])
        all_data = all_data.fillna(all_data.mean())
        X_train = all_data[: train.shape[0]]
        X_test = all_data[train.shape[0] :]
        """,
        [("SL301", 5)],
    ),
    "scaler fitted on train and test combined": (
        """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        X_all = np.concatenate([X_train, X_test])
        sc = StandardScaler().fit(X_all)
        X_test_s = sc.transform(X_test)
        """,
        [("SL201", 4)],
    ),
    "scaler on whole training set before validation split": (
        """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        X_train = StandardScaler().fit_transform(X_train)
        X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train)
        """,
        [("SL101", 3)],
    ),
    "smote on training set before cross-validation": (
        """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        X_res, y_res = SMOTE().fit_resample(X_train, y_train)
        cross_val_score(model, X_res, y_res, cv=5)
        """,
        [("SL103", 3)],
    ),
    "helper function that scales its input": (
        """
        def normalise(x):
            return MinMaxScaler().fit_transform(x)
        X = normalise(X)
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        """,
        [("SL101", 4)],
    ),
    "helper cleaning function run on test file": (
        """
        def clean(df):
            df["Age"] = df["Age"].fillna(df["Age"].median())
            return df
        train = pd.read_csv("train.csv")
        test = pd.read_csv("test.csv")
        train = clean(train)
        test = clean(test)
        """,
        [("SL201", 8)],
    ),
    "standardised in one branch of an if": (
        """
        def run(df, standardize):
            if standardize:
                X = (df - df.mean()) / df.std()
            else:
                X = df
            return train_test_split(X, y)
        """,
        [("SL301", 4)],
    ),
    "splitter stored on self": (
        """
        class Stacker:
            def fit(self, X, y):
                X = StandardScaler().fit_transform(X)
                for tr, te in self.kfold.split(X, y):
                    pass
        """,
        [("SL101", 4)],
    ),
    "k chosen by test accuracy": (
        """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        scores = []
        for k in range(1, 30):
            knn = KNeighborsClassifier(n_neighbors=k)
            knn.fit(X_train, y_train)
            scores.append(accuracy_score(y_test, knn.predict(X_test)))
        """,
        [("SL202", 6)],
    ),
}

CLEAN = {
    "pipeline with split": """
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        model = make_pipeline(StandardScaler(), LogisticRegression())
        model.fit(X_train, y_train)
        model.score(X_test, y_test)
        """,
    "scaler fitted on train": """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        scaler = StandardScaler().fit(X_train)
        X_train = scaler.transform(X_train)
        X_test = scaler.transform(X_test)
        """,
    "pipeline in cross validation and search": """
        pipe = Pipeline([("sc", StandardScaler()), ("sel", SelectKBest(k=5)), ("m", SVC())])
        cross_val_score(pipe, X, y, cv=5)
        GridSearchCV(pipe, {"m__C": [1, 10]}).fit(X, y)
        """,
    "final refit on all data after evaluation": """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        model.fit(X_train, y_train)
        print(model.score(X_test, y_test))
        model.fit(X, y)
        joblib.dump(model, "model.joblib")
        """,
    "label encoding of target": """
        y = LabelEncoder().fit_transform(y)
        X = OneHotEncoder().fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        """,
    "validation split for early stopping": """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train)
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)])
        """,
    "statistics from train applied to test": """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        means = X_train.mean()
        X_train = X_train.fillna(means)
        X_test = X_test.fillna(means)
        """,
    "row-wise statistic": """
        df["avg_score"] = df[["a", "b", "c"]].mean(axis=1)
        train, test = train_test_split(df)
        """,
    "quantile used as split cutoff": """
        cutoff = df["date"].quantile(0.8)
        train = df[df["date"] <= cutoff]
        test = df[df["date"] > cutoff]
        """,
    "test_size variable is not test data": """
        test_size = 0.25
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size)
        model.fit(X_train, y_train)
        """,
    "groupby on non-target column": """
        df["city_count"] = df.groupby("city")["id"].transform("count")
        y = df["price"]
        X_train, X_test, y_train, y_test = train_test_split(df.drop(columns="price"), y)
        """,
    "eda statistics are not flagged": """
        print(df.describe())
        print(df["age"].mean())
        train, test = train_test_split(df)
        """,
    "second half of a split named as training data": """
        X_train1, X_train2, y_train1, y_train2 = train_test_split(X, y, test_size=0.5)
        base.fit(X_train1, y_train1)
        stacker.fit(X_train2, y_train2)
        """,
    "calibration set is not test data": """
        X_train, X_cal, y_train, y_cal = train_test_split(X, y)
        model.fit(X_train, y_train)
        CalibratedClassifierCV(model, cv="prefit").fit(X_cal, y_cal)
        """,
    "custom search class fitted on training data": """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        search = MySearchCV(pipe, params)
        search.fit(X_train, y_train)
        """,
    "normalising by a sum is not flagged": """
        weights = counts / counts.sum()
        train_test_split(weights)
        """,
    "element of a tuple is not a row split": """
        parts = load()
        part_train = parts[0]
        model.fit(parts)
        """,
    "polynomial features are stateless": """
        X = PolynomialFeatures(2).fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        """,
    "final refit on train and test combined": """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        model.fit(X_train, y_train)
        print(model.score(X_test, y_test))
        final = model.fit(np.vstack([X_train, X_test]), np.hstack([y_train, y_test]))
        """,
    "k chosen on a validation set": """
        X_tr, X_val, y_tr, y_val = train_test_split(X, y)
        for k in range(1, 30):
            knn = KNeighborsClassifier(n_neighbors=k).fit(X_tr, y_tr)
            print(k, knn.score(X_val, y_val))
        """,
    "models compared in a cv loop": """
        for train_idx, test_idx in KFold(5).split(X):
            model = Ridge(alpha=1.0).fit(X[train_idx], y[train_idx])
            print(model.score(X[test_idx], y[test_idx]))
        """,
    "test statistic that never reaches a model": """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        test_time = np.array(test_time) / np.max(test_time)
        plt.bar(names, test_time)
        """,
    "comparing models from a dict": """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        models = {"lr": LogisticRegression(C=2.0), "svc": SVC(C=2.0)}
        for name, base in models.items():
            clf = OneVsRestClassifier(base).fit(X_train, y_train)
            print(name, clf.score(X_test, y_test))
        """,
    "threshold tuned with cross-validation folds": """
        for t in [0.5, 0.7, 0.9]:
            for fold, (tr, te) in enumerate(StratifiedKFold(5).split(X, y)):
                clf = SelfTrainingClassifier(SVC(), threshold=t).fit(X[tr], y[tr])
                print(t, clf.score(X[te], y[te]))
        """,
    "comparing several models on the test set": """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        for name, clf in [("lr", LogisticRegression()), ("rf", RandomForestClassifier())]:
            clf.fit(X_train, y_train)
            print(name, clf.score(X_test, y_test))
        """,
    "label encoder fitted on test is not leakage": """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        X_test[:, 0] = LabelEncoder().fit_transform(X_test[:, 0])
        """,
    "test data used only to watch the loss": """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test))
        """,
    "early stopping configured on the constructor": """
        X_tr, X_val, y_tr, y_val = train_test_split(X, y)
        model = XGBClassifier(early_stopping_rounds=10)
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)])
        """,
    "random undersampling before split": """
        X_res, y_res = RandomUnderSampler().fit_resample(X, y)
        down = resample(majority, replace=False, n_samples=len(minority))
        X_train, X_test, y_train, y_test = train_test_split(X_res, y_res)
        """,
    "test set fetched from a dict is not a row split": """
        X_tr = SMOTE().fit_resample(X_tr, y_tr)
        X_test = best_split["X_test"]
        """,
    "numpy mean of scores": """
        scores = cross_val_score(make_pipeline(StandardScaler(), SVC()), X, y)
        print(np.mean(scores))
        """,
    "scaler on train then pipeline cv on raw train": """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        cross_val_score(make_pipeline(StandardScaler(), SVC()), X_train, y_train)
        """,
}


@pytest.mark.parametrize("name", LEAKY)
def test_leaky_snippet(name):
    code, expected = LEAKY[name]
    assert lint(code) == expected


@pytest.mark.parametrize("name", CLEAN)
def test_clean_snippet(name):
    assert codes(CLEAN[name]) == []


def test_suppression_comment():
    code = """
    X = StandardScaler().fit_transform(X)  # splitlint: ignore[SL101]
    X_s = StandardScaler().fit_transform(X)  # noqa: SL102
    train_test_split(X_s, y)
    """
    assert lint(code) == [("SL101", 3)]


def test_bare_suppression_hides_every_rule():
    code = """
    X = StandardScaler().fit_transform(X)  # splitlint: ignore
    train_test_split(X, y)
    """
    assert lint(code) == []


def test_early_stopping_set_on_constructor_is_seen():
    code = """
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    model = XGBClassifier(n_estimators=1000, early_stopping_rounds=10)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)])
    """
    assert lint(code) == [("SL201", 4)]


def test_model_refit_on_train_and_holdout_then_used_on_submission_file():
    code = """
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    model.fit(X_train, y_train)
    print(model.score(X_test, y_test))
    model.fit(pd.concat([X_train, X_test]), pd.concat([y_train, y_test]))
    submission = model.predict(test)
    """
    assert lint(code) == []


def test_enumerated_cv_split():
    code = """
    for fold, (tr, va) in enumerate(KFold(5).split(X_train)):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_train[tr])
        X_va = sc.transform(X_train[va])
    """
    assert lint(code) == []


def test_refit_on_training_part_is_not_the_full_data_fit():
    code = """
    tree = DecisionTreeClassifier()
    tree.fit(X, y)
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    tree.fit(X_train, y_train)
    tree.predict(X_test)
    """
    assert lint(code) == []


def test_fit_on_all_training_data_then_predict_separate_test_file():
    code = """
    train_X, val_X, train_y, val_y = train_test_split(X, y)
    model.fit(train_X, train_y)
    print(model.score(val_X, val_y))
    final = RandomForestRegressor().fit(X, y)
    test_X = pd.read_csv("test.csv")[features]
    final.predict(test_X)
    """
    assert lint(code) == []


def test_full_data_refit_predicting_test_file_that_shares_a_feature_list():
    code = """
    features = ["a", "b"]
    X = home[features]
    train_X, val_X, train_y, val_y = train_test_split(X, y)
    full = RandomForestRegressor().fit(X, y)
    test_X = test_data[features]
    full.predict(test_X)
    """
    assert lint(code) == []
