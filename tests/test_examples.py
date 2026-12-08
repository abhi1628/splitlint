"""The shipped examples double as end-to-end tests of the static checker."""

from pathlib import Path

import pytest

from splitlint.analyzer import analyze_blocks
from splitlint.source import load

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"

EXPECTED = {
    "leaky/01_scale_before_split.py": {"SL101"},
    "leaky/02_select_features_on_noise.py": {"SL102"},
    "leaky/03_oversample_before_split.py": {"SL103"},
    "leaky/04_fit_on_test.py": {"SL201"},
    "leaky/05_impute_with_global_stats.py": {"SL301"},
    "leaky/06_target_encoding.py": {"SL302"},
    "notebooks/leaky_workflow.ipynb": {"SL101", "SL301"},
}


def codes(path: Path) -> set[str]:
    return {f.code for f in analyze_blocks(load(path))}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_leaky_example(name):
    assert codes(EXAMPLES / name) == EXPECTED[name]


@pytest.mark.parametrize(
    "path",
    sorted((EXAMPLES / "clean").glob("*.py")) + [EXAMPLES / "notebooks" / "clean_workflow.ipynb"],
    ids=lambda p: p.name,
)
def test_clean_example(path):
    assert codes(path) == set()


def test_every_leaky_script_is_listed():
    scripts = {f"leaky/{p.name}" for p in (EXAMPLES / "leaky").glob("*.py")}
    assert scripts <= set(EXPECTED)
