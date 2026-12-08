"""Audit a train/test split for leakage that only shows up in the data.

Checks:
    A101  rows in the test set that also appear in the training set
    A102  group values (customers, patients, sessions) present in both sets
    A103  test rows that are older than the newest training row
    A104  identifier-like columns that are almost unique per row
    A105  single features that predict the target almost perfectly on their own

When A104 or A105 flag a feature, a gradient boosting model is trained twice, with
and without the flagged features, and the drop in test score is reported as the
leakage impact.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

ID_HINTS = ("id", "uuid", "guid", "key", "index", "idx", "number", "no")


@dataclass
class Check:
    code: str
    title: str
    status: str  # "ok", "warn" or "skip"
    summary: str
    details: list[str] = field(default_factory=list)


@dataclass
class AuditReport:
    target: str
    task: str
    metric: str
    train_rows: int
    test_rows: int
    checks: list[Check]
    flagged_features: list[str]
    score_all: float | None = None
    score_without: float | None = None

    @property
    def impact(self) -> float | None:
        if self.score_all is None or self.score_without is None:
            return None
        return round(self.score_all - self.score_without, 4)

    @property
    def warnings(self) -> list[Check]:
        return [c for c in self.checks if c.status == "warn"]

    def to_text(self, train_name: str = "train", test_name: str = "test") -> str:
        lines = [
            f"Audit of {train_name} ({self.train_rows:,} rows) and {test_name} "
            f"({self.test_rows:,} rows), target '{self.target}' ({self.task})",
            "",
        ]
        for check in self.checks:
            lines.append(f"{check.code}  {check.title:<26} {check.status.upper():<5} {check.summary}")
            lines.extend(f"      {detail}" for detail in check.details)
        lines.append("")
        if self.impact is not None:
            lines.append(
                f"Leakage impact: test {self.metric} {self.score_all:.3f} with all features, "
                f"{self.score_without:.3f} without {', '.join(self.flagged_features)} "
                f"(difference {self.impact:+.3f})."
            )
        count = len(self.warnings)
        lines.append(f"{count} warning{'s' if count != 1 else ''}." if count else "No leakage found.")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "target": self.target,
            "task": self.task,
            "metric": self.metric,
            "train_rows": self.train_rows,
            "test_rows": self.test_rows,
            "checks": [c.__dict__ for c in self.checks],
            "flagged_features": self.flagged_features,
            "score_all": self.score_all,
            "score_without": self.score_without,
            "impact": self.impact,
        }


def infer_task(y: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(y) or not pd.api.types.is_numeric_dtype(y):
        return "binary classification" if y.nunique() == 2 else "multiclass classification"
    if pd.api.types.is_integer_dtype(y) and y.nunique() <= 20:
        return "binary classification" if y.nunique() == 2 else "multiclass classification"
    return "regression"


def _encode(frame: pd.DataFrame, reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """Turn every column into numbers a tree can split on. Missing values stay NaN."""
    reference = frame if reference is None else reference
    out = pd.DataFrame(index=frame.index)
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_bool_dtype(series):
            out[column] = series.astype(float)
        elif pd.api.types.is_numeric_dtype(series):
            out[column] = series.astype(float)
        elif pd.api.types.is_datetime64_any_dtype(series):
            out[column] = series.astype("int64").astype(float).where(series.notna())
        else:
            categories = pd.Index(reference[column].astype(str).unique())
            codes = categories.get_indexer(series.astype(str)).astype(float)
            codes[codes < 0] = np.nan
            out[column] = codes
    return out


def _row_keys(frame: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(frame.astype(str), index=False)


def check_duplicates(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> Check:
    if not features:
        return Check("A101", "duplicate rows", "skip", "no feature columns")
    train_keys = set(_row_keys(train[features]))
    shared = _row_keys(test[features]).isin(train_keys)
    count = int(shared.sum())
    if count == 0:
        return Check("A101", "duplicate rows", "ok", "no test row appears in train")
    share = count / len(test)
    return Check(
        "A101",
        "duplicate rows",
        "warn",
        f"{count:,} test rows ({share:.1%}) have identical features in train",
        ["Drop duplicates before splitting. Identifier columns are ignored in this comparison."],
    )


def check_groups(train: pd.DataFrame, test: pd.DataFrame, group: str | None) -> Check:
    if not group:
        return Check("A102", "group overlap", "skip", "no --group column given")
    shared = set(train[group].dropna()) & set(test[group].dropna())
    if not shared:
        return Check("A102", "group overlap", "ok", f"no '{group}' value is in both sets")
    rows = int(test[group].isin(shared).sum())
    return Check(
        "A102",
        "group overlap",
        "warn",
        f"{len(shared):,} '{group}' values are in both sets, covering {rows:,} test rows "
        f"({rows / len(test):.1%})",
        ["Use GroupShuffleSplit or GroupKFold so each group lands on one side."],
    )


def check_time(train: pd.DataFrame, test: pd.DataFrame, time: str | None) -> Check:
    if not time:
        return Check("A103", "time overlap", "skip", "no --time column given")
    train_time = pd.to_datetime(train[time], errors="coerce")
    test_time = pd.to_datetime(test[time], errors="coerce")
    latest = train_time.max()
    earlier = int((test_time < latest).sum())
    if earlier == 0:
        return Check("A103", "time overlap", "ok", f"every test row is after {latest.date()}")
    return Check(
        "A103",
        "time overlap",
        "warn",
        f"{earlier:,} test rows ({earlier / len(test):.1%}) are older than the newest train row "
        f"({latest.date()})",
        ["For forecasting, split by time: train on the past, test on the future."],
    )


def check_identifiers(train: pd.DataFrame, features: list[str]) -> tuple[Check, list[str]]:
    flagged: list[str] = []
    details: list[str] = []
    for column in features:
        series = train[column]
        if pd.api.types.is_float_dtype(series) or pd.api.types.is_bool_dtype(series):
            continue
        ratio = series.nunique(dropna=True) / max(len(series), 1)
        tokens = column.lower().replace("-", "_").split("_")
        named_like_id = any(hint in tokens for hint in ID_HINTS)
        if ratio >= 0.95 or (named_like_id and ratio >= 0.5):
            flagged.append(column)
            details.append(f"{column}: {ratio:.0%} unique values")
    if not flagged:
        return Check("A104", "identifier columns", "ok", "none found"), []
    return (
        Check(
            "A104",
            "identifier columns",
            "warn",
            ", ".join(flagged),
            details + ["Identifiers can encode row order or time. Drop them unless they are real features."],
        ),
        flagged,
    )


def _single_feature_scores(
    X: pd.DataFrame, y: pd.Series, task: str, max_rows: int, random_state: int
) -> dict[str, float]:
    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=random_state)
        y = y.loc[X.index]
    if task == "regression":
        model = DecisionTreeRegressor(max_depth=4, random_state=random_state)
        cv = KFold(5, shuffle=True, random_state=random_state)
        scoring = "r2"
    else:
        model = DecisionTreeClassifier(max_depth=4, random_state=random_state)
        cv = StratifiedKFold(5, shuffle=True, random_state=random_state)
        scoring = "roc_auc" if task.startswith("binary") else "accuracy"
    scores = {}
    for column in X.columns:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            values = cross_val_score(model, X[[column]], y, cv=cv, scoring=scoring)
        scores[column] = float(np.nanmean(values))
    return scores


def check_single_features(
    X: pd.DataFrame, y: pd.Series, task: str, threshold: float, max_rows: int, random_state: int
) -> tuple[Check, list[str]]:
    scores = _single_feature_scores(X, y, task, max_rows, random_state)
    metric = {"regression": "R2", "binary classification": "AUC"}.get(task, "accuracy")
    if task.startswith("multiclass"):
        baseline = y.value_counts(normalize=True).max()
        limit = baseline + threshold * (1 - baseline)
    else:
        limit = threshold
    flagged = [c for c, s in sorted(scores.items(), key=lambda kv: -kv[1]) if s >= limit]
    top = sorted(scores.items(), key=lambda kv: -kv[1])[:3]
    if not flagged:
        best = ", ".join(f"{c} {s:.2f}" for c, s in top)
        return Check("A105", "single-feature power", "ok", f"strongest: {best} ({metric})"), []
    details = [f"{c}: {metric} {scores[c]:.3f} using this column alone" for c in flagged]
    details.append("A single column this predictive is often computed from the target or recorded after it.")
    return Check("A105", "single-feature power", "warn", ", ".join(flagged), details), flagged


def _test_score(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    task: str,
    random_state: int,
) -> float:
    if X_train.shape[1] == 0:
        return float("nan")
    if task == "regression":
        model = HistGradientBoostingRegressor(random_state=random_state)
        model.fit(X_train, y_train)
        return float(r2_score(y_test, model.predict(X_test)))
    model = HistGradientBoostingClassifier(random_state=random_state)
    model.fit(X_train, y_train)
    if task.startswith("binary"):
        positive = model.classes_[1]
        return float(roc_auc_score(y_test == positive, model.predict_proba(X_test)[:, 1]))
    return float(accuracy_score(y_test, model.predict(X_test)))


def audit(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
    group: str | None = None,
    time: str | None = None,
    drop: list[str] | None = None,
    threshold: float = 0.95,
    max_rows: int = 20_000,
    random_state: int = 0,
) -> AuditReport:
    """Run every check on a train/test pair and return a report."""
    for name, frame in (("train", train), ("test", test)):
        missing = [c for c in [target, group, time] if c and c not in frame.columns]
        if missing:
            raise ValueError(f"{name} data has no column {', '.join(map(repr, missing))}")
    drop = list(drop or [])
    features = [c for c in train.columns if c not in {target, *drop} and c in test.columns]
    task = infer_task(train[target])
    metric = {"regression": "R2", "binary classification": "AUC"}.get(task, "accuracy")

    candidate_features = [c for c in features if c not in {group, time}]
    id_check, id_flagged = check_identifiers(train, candidate_features)
    checks = [
        check_duplicates(train, test, [c for c in features if c not in id_flagged]),
        check_groups(train, test, group),
        check_time(train, test, time),
        id_check,
    ]

    X_train = _encode(train[features])
    X_test = _encode(test[features], reference=train[features])
    y_train = train[target]
    y_test = test[target]
    power_check, power_flagged = check_single_features(
        X_train[candidate_features], y_train, task, threshold, max_rows, random_state
    )
    checks.append(power_check)

    flagged = list(dict.fromkeys(power_flagged + id_flagged))
    report = AuditReport(target, task, metric, len(train), len(test), checks, flagged)
    if flagged:
        model_features = [c for c in features if c not in {group, time}]
        kept = [c for c in model_features if c not in flagged]
        report.score_all = _test_score(
            X_train[model_features], y_train, X_test[model_features], y_test, task, random_state
        )
        report.score_without = _test_score(X_train[kept], y_train, X_test[kept], y_test, task, random_state)
    return report
