import json

from splitlint.analyzer import analyze_blocks
from splitlint.source import discover, load


def write_notebook(path, cells):
    notebook = {
        "cells": [
            {
                "cell_type": kind,
                "metadata": {},
                "source": source,
                **({"outputs": [], "execution_count": None} if kind == "code" else {}),
            }
            for kind, source in cells
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(notebook))


def test_notebook_cells_are_read_in_order(tmp_path):
    path = tmp_path / "leaky.ipynb"
    write_notebook(
        path,
        [
            ("markdown", "# Title"),
            ("code", "%matplotlib inline\nX = StandardScaler().fit_transform(X)"),
            ("markdown", "Split"),
            ("code", ["X_train, X_test, y_train, y_test = ", "train_test_split(X, y)"]),
        ],
    )
    blocks = load(path)
    assert [b.cell for b in blocks] == [2, 4]
    findings = analyze_blocks(blocks)
    assert [(f.code, f.block.cell, f.line) for f in findings] == [("SL101", 2, 2)]
    assert findings[0].location.endswith("leaky.ipynb:cell 2:2")
    assert "cell 4, line 1" in findings[0].message


def test_cell_with_syntax_error_does_not_stop_the_rest(tmp_path):
    path = tmp_path / "broken.ipynb"
    write_notebook(
        path, [("code", "def broken(:"), ("code", "X = PCA().fit_transform(X)\ntrain_test_split(X)")]
    )
    blocks = load(path)
    assert blocks[0].error and blocks[1].error is None
    assert [f.code for f in analyze_blocks(blocks)] == ["SL101"]


def test_shell_escapes_are_ignored(tmp_path):
    path = tmp_path / "nb.ipynb"
    write_notebook(path, [("code", "!pip install scikit-learn\nfiles = !ls\nx = 1")])
    assert load(path)[0].error is None


def test_discover_skips_checkpoints_and_excludes(tmp_path):
    (tmp_path / "a.py").write_text("x = 1")
    (tmp_path / "skip_me.py").write_text("x = 1")
    (tmp_path / ".ipynb_checkpoints").mkdir()
    (tmp_path / ".ipynb_checkpoints" / "b.ipynb").write_text("{}")
    found = discover([tmp_path], exclude=["*skip_me.py"])
    assert [p.name for p in found] == ["a.py"]


def test_indented_cell_is_dedented(tmp_path):
    path = tmp_path / "indented.ipynb"
    write_notebook(path, [("code", "    X = StandardScaler().fit_transform(X)\n    train_test_split(X, y)")])
    blocks = load(path)
    assert blocks[0].error is None
    assert [f.code for f in analyze_blocks(blocks)] == ["SL101"]


def test_invalid_escape_does_not_warn(tmp_path, recwarn):
    path = tmp_path / "escape.py"
    path.write_text('pattern = "\\d+ \\m"\n')
    load(path)
    assert not [w for w in recwarn if issubclass(w.category, SyntaxWarning)]


def test_discover_skips_installed_packages(tmp_path):
    (tmp_path / "env" / "Lib" / "site-packages" / "sklearn").mkdir(parents=True)
    (tmp_path / "env" / "Lib" / "site-packages" / "sklearn" / "x.py").write_text("x = 1\n")
    (tmp_path / "train.py").write_text("x = 1\n")
    assert [p.name for p in discover([tmp_path])] == ["train.py"]
