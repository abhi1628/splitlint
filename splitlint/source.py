"""Load Python scripts and Jupyter notebooks as parsed code blocks.

A script is one block. A notebook gives one block per code cell, in the order the
cells appear in the file. Cells are numbered from 1 counting markdown cells too, the
way Jupyter and VS Code count them. IPython magics and shell escapes are blanked out so the
rest of the cell still parses.
"""

from __future__ import annotations

import ast
import json
import re
import textwrap
import warnings
from dataclasses import dataclass, field
from pathlib import Path

_MAGIC = re.compile(r"^\s*([%!?]|\w+\s*=\s*!)")
_SUPPRESS = re.compile(r"#\s*(?:splitlint:\s*ignore|noqa)(?:\[([A-Z0-9,\s]+)\]|:\s*([A-Z0-9,\s]+))?")


@dataclass
class Block:
    """One parsed unit of code: a whole script, or one notebook cell."""

    path: Path
    tree: ast.Module | None
    cell: int | None = None
    error: str | None = None
    suppressions: dict[int, set[str] | None] = field(default_factory=dict)

    def location(self, line: int) -> str:
        if self.cell is None:
            return f"{self.path}:{line}"
        return f"{self.path}:cell {self.cell}:{line}"


def _suppressions(source: str) -> dict[int, set[str] | None]:
    """Map line number to suppressed rule codes. None means every rule."""
    result: dict[int, set[str] | None] = {}
    for number, line in enumerate(source.splitlines(), start=1):
        match = _SUPPRESS.search(line)
        if not match:
            continue
        codes = match.group(1) or match.group(2)
        if codes and codes.strip():
            result[number] = {c.strip() for c in codes.split(",") if c.strip()}
        else:
            result[number] = None
    return result


def _parse(path: Path, source: str, cell: int | None) -> Block:
    # Invalid escape sequences in user code raise SyntaxWarning on Python 3.12+. They are
    # the author's problem, not ours, so keep them off the terminal.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError as exc:
            # Notebook cells pasted with leading indentation still run in IPython 8+.
            dedented = textwrap.dedent(source)
            if dedented == source:
                return Block(path, None, cell, error=f"syntax error on line {exc.lineno}: {exc.msg}")
            try:
                tree = ast.parse(dedented, filename=str(path))
            except SyntaxError:
                return Block(path, None, cell, error=f"syntax error on line {exc.lineno}: {exc.msg}")
    return Block(path, tree, cell, suppressions=_suppressions(source))


def _strip_magics(source: str) -> str:
    lines = []
    for line in source.splitlines():
        lines.append("" if _MAGIC.match(line) else line)
    return "\n".join(lines)


def load(path: Path) -> list[Block]:
    """Return the code blocks of a .py or .ipynb file."""
    if path.suffix == ".ipynb":
        try:
            notebook = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return [Block(path, None, error=f"cannot read notebook: {exc}")]
        blocks = []
        for number, cell in enumerate(notebook.get("cells", []), start=1):
            if cell.get("cell_type") != "code":
                continue
            source = cell.get("source", "")
            if isinstance(source, list):
                source = "".join(source)
            blocks.append(_parse(path, _strip_magics(source), number))
        return blocks
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        return [Block(path, None, error=f"cannot read file: {exc}")]
    return [_parse(path, source, None)]


def discover(paths: list[Path], exclude: list[str] | None = None) -> list[Path]:
    """Expand directories into the .py and .ipynb files they contain."""
    exclude = exclude or []
    skip_dirs = {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".ipynb_checkpoints",
        "node_modules",
        "site-packages",
        "dist-packages",
        ".tox",
    }
    found: list[Path] = []
    for path in paths:
        if path.is_dir():
            for item in sorted(path.rglob("*")):
                if any(part in skip_dirs for part in item.parts):
                    continue
                if item.suffix in {".py", ".ipynb"} and item.is_file():
                    found.append(item)
        else:
            found.append(path)
    return [p for p in found if not any(p.match(pattern) for pattern in exclude)]
