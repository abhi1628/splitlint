import numpy as np
import pandas as pd
import pytest

from splitlint.audit import audit, infer_task


def make_frame(n, seed, leak=False, start="2023-01-01"):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "user": rng.integers(0, n, n),
            "when": pd.date_range(start, periods=n, freq="D"),
            "a": rng.normal(size=n),
            "b": rng.choice(["x", "y", "z"], n),
        }
    )
    frame["label"] = (frame["a"] + rng.normal(scale=1.0, size=n) > 0).astype(int)
    if leak:
        frame["refund"] = frame["label"] * rng.uniform(5, 10, n)
    return frame


def status(report, code):
    return next(c.status for c in report.checks if c.code == code)


def test_clean_split_has_no_warnings():
    train = make_frame(600, 0)
    test = make_frame(200, 1, start="2025-01-01")
    test["user"] += 10_000
    report = audit(train, test, target="label", group="user", time="when")
    assert report.warnings == []
    assert report.impact is None


def test_each_leak_is_reported():
    train = make_frame(600, 0, leak=True)
    test = make_frame(200, 1, leak=True, start="2023-06-01")
    test = pd.concat([test, train.head(20)], ignore_index=True)
    report = audit(train, test, target="label", group="user", time="when")
    assert status(report, "A101") == "warn"
    assert status(report, "A102") == "warn"
    assert status(report, "A103") == "warn"
    assert status(report, "A105") == "warn"
    assert report.flagged_features == ["refund"]
    assert report.impact > 0.1


def test_identifier_column_is_flagged():
    train = make_frame(300, 0)
    test = make_frame(100, 1)
    train["order_id"] = np.arange(300)
    test["order_id"] = np.arange(300, 400)
    report = audit(train, test, target="label")
    assert status(report, "A104") == "warn"
    assert "order_id" in report.flagged_features


def test_regression_target():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"x": rng.normal(size=400)})
    frame["copy_of_y"] = frame["x"] * 3
    frame["y"] = frame["x"] * 3 + rng.normal(scale=0.01, size=400)
    report = audit(frame.iloc[:300], frame.iloc[300:], target="y")
    assert report.task == "regression"
    assert report.metric == "R2"


def test_missing_target_column():
    frame = make_frame(50, 0)
    with pytest.raises(ValueError, match="no column 'nope'"):
        audit(frame, frame, target="nope")


@pytest.mark.parametrize(
    ("values", "task"),
    [
        ([0, 1, 1, 0], "binary classification"),
        (["a", "b", "c"], "multiclass classification"),
        ([0.5, 1.2, 3.3], "regression"),
    ],
)
def test_infer_task(values, task):
    assert infer_task(pd.Series(values)) == task
