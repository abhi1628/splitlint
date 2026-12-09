"""Score inflation caused by each leak type on public datasets.

Protocol, repeated over random seeds:
  1. Set aside an untouched holdout H (25%). The rest, D, is "the data the notebook author has".
  2. Run the leaky workflow on D: it reports a score on its own test split of D (reported score).
  3. Apply the leaky workflow's final model, exactly as fitted, to H (true score).
  4. Do the same for the corrected workflow.
Optimism = reported - true. A valid workflow has optimism near zero; a leak shows up as
positive optimism. Results go to inflation_results.json.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.datasets import load_iris
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, mean_absolute_error, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/data")


def holdout(X, y, seed, stratify=True):
    return train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y if stratify else None)


# ---------------------------------------------------------------- datasets


def iris():
    d = load_iris(as_frame=True)
    return d.data, d.target


def pima():
    cols = ["preg", "glucose", "bp", "skin", "insulin", "bmi", "pedigree", "age", "outcome"]
    df = pd.read_csv(DATA / "pima.csv", header=None, names=cols)
    return df.drop(columns="outcome"), df["outcome"]


def titanic():
    df = pd.read_csv(DATA / "titanic.csv")
    X = pd.DataFrame(
        {
            "pclass": df.Pclass,
            "sex": (df.Sex == "female").astype(int),
            "age": df.Age,
            "sibsp": df.SibSp,
            "parch": df.Parch,
            "fare": df.Fare,
            "ticket": df.Ticket,
        }
    )
    return X, df.Survived


def creditcard():
    df = pd.read_csv(DATA / "creditcard.csv")
    return df.drop(columns=["Class", "Time"]), df["Class"]


def telco():
    df = pd.read_csv(DATA / "telco.csv")
    df["TotalCharges"] = pd.to_numeric(df.TotalCharges, errors="coerce").fillna(0)
    y = (df.pop("Churn") == "Yes").astype(int)
    df = df.drop(columns="customerID")
    X = pd.get_dummies(df, drop_first=True).astype(float)
    return X, y


# ---------------------------------------------------------------- experiments
# Each returns (reported, true) for the leaky and the clean workflow.


def exp_scale_before_split(X, y, seed):
    """SL101: StandardScaler fitted on all of D before train_test_split."""
    Xd, Xh, yd, yh = holdout(X, y, seed)
    out = {}
    # leaky
    sc = StandardScaler().fit(Xd)
    Xs = sc.transform(Xd)
    Xtr, Xte, ytr, yte = train_test_split(Xs, yd, test_size=0.25, random_state=seed, stratify=yd)
    m = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
    out["leaky"] = (accuracy_score(yte, m.predict(Xte)), accuracy_score(yh, m.predict(sc.transform(Xh))))
    # clean
    Xtr, Xte, ytr, yte = train_test_split(Xd, yd, test_size=0.25, random_state=seed, stratify=yd)
    p = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, ytr)
    out["clean"] = (accuracy_score(yte, p.predict(Xte)), accuracy_score(yh, p.predict(Xh)))
    return out


def exp_pima_impute_scale(X, y, seed):
    """SL301 + SL101: zeros replaced by the global mean and scaled before the split. AUC."""
    zero_cols = ["glucose", "bp", "skin", "insulin", "bmi"]
    Xd, Xh, yd, yh = holdout(X, y, seed)
    out = {}

    def fill(frame, means):
        frame = frame.copy()
        for c in zero_cols:
            frame[c] = frame[c].replace(0, means[c])
        return frame

    # leaky: means of all of D
    means = Xd[zero_cols].replace(0, np.nan).mean()
    Xf = fill(Xd, means)
    sc = StandardScaler().fit(Xf)
    Xtr, Xte, ytr, yte = train_test_split(sc.transform(Xf), yd, test_size=0.25, random_state=seed, stratify=yd)
    m = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
    out["leaky"] = (
        roc_auc_score(yte, m.predict_proba(Xte)[:, 1]),
        roc_auc_score(yh, m.predict_proba(sc.transform(fill(Xh, means)))[:, 1]),
    )
    # clean: means and scaler from the training part
    Xtr, Xte, ytr, yte = train_test_split(Xd, yd, test_size=0.25, random_state=seed, stratify=yd)
    means = Xtr[zero_cols].replace(0, np.nan).mean()
    sc = StandardScaler().fit(fill(Xtr, means))
    m = LogisticRegression(max_iter=2000).fit(sc.transform(fill(Xtr, means)), ytr)
    out["clean"] = (
        roc_auc_score(yte, m.predict_proba(sc.transform(fill(Xte, means)))[:, 1]),
        roc_auc_score(yh, m.predict_proba(sc.transform(fill(Xh, means)))[:, 1]),
    )
    return out


def exp_titanic_target_encoding(X, y, seed):
    """SL302: Ticket replaced by the survival rate of its ticket group, computed on all of D."""
    Xd, Xh, yd, yh = holdout(X, y, seed)
    num = ["pclass", "sex", "age", "sibsp", "parch", "fare"]
    out = {}

    def encode(frame, rates, prior):
        enc = frame[num].copy()
        enc["age"] = enc["age"].fillna(28.0)
        enc["ticket_rate"] = frame["ticket"].map(rates).fillna(prior)
        return enc

    def model():
        return HistGradientBoostingClassifier(max_iter=200, random_state=0)

    # leaky: rates from all of D
    rates = yd.groupby(Xd["ticket"]).mean()
    prior = yd.mean()
    E = encode(Xd, rates, prior)
    Xtr, Xte, ytr, yte = train_test_split(E, yd, test_size=0.25, random_state=seed, stratify=yd)
    m = model().fit(Xtr, ytr)
    out["leaky"] = (
        roc_auc_score(yte, m.predict_proba(Xte)[:, 1]),
        roc_auc_score(yh, m.predict_proba(encode(Xh, rates, prior))[:, 1]),
    )
    # clean: rates from the training part only
    Xtr, Xte, ytr, yte = train_test_split(Xd, yd, test_size=0.25, random_state=seed, stratify=yd)
    rates = ytr.groupby(Xtr["ticket"]).mean()
    prior = ytr.mean()
    m = model().fit(encode(Xtr, rates, prior), ytr)
    out["clean"] = (
        roc_auc_score(yte, m.predict_proba(encode(Xte, rates, prior))[:, 1]),
        roc_auc_score(yh, m.predict_proba(encode(Xh, rates, prior))[:, 1]),
    )
    return out


def exp_smote_before_split(X, y, seed):
    """SL103: SMOTE on all of D, then train_test_split. Minority-class F1 and average precision."""
    Xd, Xh, yd, yh = holdout(X, y, seed)
    out = {}

    def model():
        return HistGradientBoostingClassifier(max_iter=200, random_state=0)

    def scores(m, Xa, ya):
        p = m.predict_proba(Xa)[:, 1]
        return {"f1": f1_score(ya, p >= 0.5), "ap": average_precision_score(ya, p)}

    Xr, yr = SMOTE(random_state=seed).fit_resample(Xd, yd)
    Xtr, Xte, ytr, yte = train_test_split(Xr, yr, test_size=0.25, random_state=seed, stratify=yr)
    m = model().fit(Xtr, ytr)
    out["leaky"] = (scores(m, Xte, yte), scores(m, Xh, yh))
    Xtr, Xte, ytr, yte = train_test_split(Xd, yd, test_size=0.25, random_state=seed, stratify=yd)
    Xr, yr = SMOTE(random_state=seed).fit_resample(Xtr, ytr)
    m = model().fit(Xr, yr)
    out["clean"] = (scores(m, Xte, yte), scores(m, Xh, yh))
    return out


def exp_select_on_test(X, y, seed):
    """SL202: k of a k-NN model chosen by test accuracy, versus chosen on a validation split."""
    Xd, Xh, yd, yh = holdout(X, y, seed)
    out = {}
    ks = range(1, 60, 2)
    Xtr, Xte, ytr, yte = train_test_split(Xd, yd, test_size=0.25, random_state=seed, stratify=yd)
    sc = StandardScaler().fit(Xtr)
    # leaky: report the best test score over all k
    best = max(
        ((accuracy_score(yte, KNeighborsClassifier(k).fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte))), k) for k in ks)
    )
    m = KNeighborsClassifier(best[1]).fit(sc.transform(Xtr), ytr)
    out["leaky"] = (best[0], accuracy_score(yh, m.predict(sc.transform(Xh))))
    # clean: choose k by cross-validation on the training part, report test once
    cv = {k: cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(k)), Xtr, ytr, cv=5).mean() for k in ks}
    k = max(cv, key=cv.get)
    p = make_pipeline(StandardScaler(), KNeighborsClassifier(k)).fit(Xtr, ytr)
    out["clean"] = (accuracy_score(yte, p.predict(Xte)), accuracy_score(yh, p.predict(Xh)))
    return out


def exp_select_features_noise(_X, _y, seed):
    """SL102 on pure noise: 2,000 random features, random labels, 200 rows."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(400, 2000))
    y = rng.integers(0, 2, 400)
    Xd, Xh, yd, yh = X[:200], X[200:], y[:200], y[200:]
    out = {}
    sel = SelectKBest(f_classif, k=20).fit(Xd, yd)
    rep = cross_val_score(LogisticRegression(max_iter=1000), sel.transform(Xd), yd, cv=5).mean()
    m = LogisticRegression(max_iter=1000).fit(sel.transform(Xd), yd)
    out["leaky"] = (rep, accuracy_score(yh, m.predict(sel.transform(Xh))))
    p = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))
    rep = cross_val_score(p, Xd, yd, cv=5).mean()
    out["clean"] = (rep, accuracy_score(yh, p.fit(Xd, yd).predict(Xh)))
    return out


def exp_timeseries_random_split(seed):
    """Daily temperatures. Leaky: a 7-day centred rolling mean (it contains the target day and
    the three days after it) as a feature, and a random split. Clean: a trailing 7-day mean of
    past days and a chronological split. MAE, lower is better.

    The true score forecasts the final year with features computable at prediction time, so the
    leaky model gets the trailing mean there, as it would in use.
    """
    df = pd.read_csv(DATA / "temps.csv", parse_dates=["Date"])
    s = df.Temp.astype(float)
    base = pd.concat({f"lag{k}": s.shift(k) for k in (1, 2, 3, 7, 14, 365)}, axis=1)
    centred = s.rolling(7, center=True).mean()
    trailing = s.shift(1).rolling(7).mean()
    data = pd.concat([base, centred.rename("c"), trailing.rename("t"), s.rename("y")], axis=1).dropna()
    data["date"] = df.Date.loc[data.index]
    final_year = data.date.dt.year == data.date.dt.year.max()
    D, H = data[~final_year], data[final_year]
    lags = list(base.columns)

    def rf():
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=seed, n_jobs=4)

    def feats(frame, window):
        return frame[lags].assign(mean7=frame[window])

    out = {}
    tr, te = train_test_split(D, test_size=0.25, random_state=seed)
    m = rf().fit(feats(tr, "c"), tr.y)
    out["leaky"] = (
        mean_absolute_error(te.y, m.predict(feats(te, "c"))),
        mean_absolute_error(H.y, m.predict(feats(H, "t"))),
    )
    cut = int(len(D) * 0.75)
    tr, te = D.iloc[:cut], D.iloc[cut:]
    m = rf().fit(feats(tr, "t"), tr.y)
    out["clean"] = (
        mean_absolute_error(te.y, m.predict(feats(te, "t"))),
        mean_absolute_error(H.y, m.predict(feats(H, "t"))),
    )
    return out


EXPERIMENTS = [
    ("Iris", "SL101 scaler before split", "accuracy", iris, exp_scale_before_split, 30),
    ("Pima diabetes", "SL101 scaler before split", "accuracy", pima, exp_scale_before_split, 30),
    ("Pima diabetes", "SL301+SL101 mean imputation and scaling before split", "ROC AUC", pima, exp_pima_impute_scale, 30),
    ("Titanic", "SL302 target encoding of Ticket before split", "ROC AUC", titanic, exp_titanic_target_encoding, 30),
    ("Telco churn", "SL101 scaler before split", "accuracy", telco, exp_scale_before_split, 30),
    ("Telco churn", "SL202 k of k-NN chosen on the test set", "accuracy", telco, exp_select_on_test, 15),
    ("Pima diabetes", "SL202 k of k-NN chosen on the test set", "accuracy", pima, exp_select_on_test, 30),
    ("Random noise (2,000 features)", "SL102 feature selection before CV", "accuracy", None, exp_select_features_noise, 30),
    ("Credit card fraud", "SL103 SMOTE before split", "minority F1 / avg. precision", creditcard, exp_smote_before_split, 5),
]


def summarise(values):
    a = np.asarray(values, dtype=float)
    half = 1.96 * a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else float("nan")
    return {"mean": float(a.mean()), "ci95": float(half), "n": int(len(a))}


def main():
    only = set(sys.argv[2:])
    results = []
    for name, leak, metric, loader, fn, seeds in EXPERIMENTS:
        if only and not any(o.lower() in (name + leak).lower() for o in only):
            continue
        X, y = loader() if loader else (None, None)
        runs = [fn(X, y, s) for s in range(seeds)]
        entry = {"dataset": name, "leak": leak, "metric": metric, "seeds": seeds}
        if isinstance(runs[0]["leaky"][0], dict):
            for key in runs[0]["leaky"][0]:
                for wf in ("leaky", "clean"):
                    rep = [r[wf][0][key] for r in runs]
                    true = [r[wf][1][key] for r in runs]
                    entry[f"{wf}_{key}"] = {
                        "reported": summarise(rep),
                        "true": summarise(true),
                        "optimism": summarise(np.subtract(rep, true)),
                    }
        else:
            for wf in ("leaky", "clean"):
                rep = [r[wf][0] for r in runs]
                true = [r[wf][1] for r in runs]
                entry[wf] = {"reported": summarise(rep), "true": summarise(true), "optimism": summarise(np.subtract(rep, true))}
        results.append(entry)
        print(json.dumps(entry), flush=True)
    ts = [exp_timeseries_random_split(s) for s in range(5)] if not only or "time" in only else []
    if ts:
        entry = {"dataset": "Daily min. temperatures (Melbourne)", "leak": "centred rolling mean as a feature + random split (audit A103)", "metric": "MAE (lower is better)", "seeds": 5}
        for wf in ("leaky", "clean"):
            rep = [r[wf][0] for r in ts]
            true = [r[wf][1] for r in ts]
            entry[wf] = {"reported": summarise(rep), "true": summarise(true), "optimism": summarise(np.subtract(true, rep))}
        results.append(entry)
        print(json.dumps(entry), flush=True)
    return results


if __name__ == "__main__":
    res = main()
    Path("/tmp/study/inflation_results.json").write_text(json.dumps(res, indent=1))
