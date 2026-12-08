import textwrap
from pathlib import Path

from splitlint.analyzer import analyze_blocks
from splitlint.source import _parse


def lint(code: str) -> list[tuple[str, int]]:
    block = _parse(Path("snippet.py"), textwrap.dedent(code), None)
    assert block.error is None, block.error
    return [(f.code, f.line) for f in analyze_blocks([block])]


def codes(code: str) -> list[str]:
    return [c for c, _ in lint(code)]
