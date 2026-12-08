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
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)])
        """,
        [("SL201", 3)],
    ),
    "keras validation_data is test": (
        """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test))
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
