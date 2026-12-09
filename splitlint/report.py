"""Output formats for static findings."""

from __future__ import annotations

import json

from splitlint.analyzer import Finding


def text(findings: list[Finding], errors: list[str], show_fix: bool = True) -> str:
    lines = []
    for finding in findings:
        lines.append(f"{finding.location}: {finding.code} {finding.message}")
        if show_fix:
            lines.append(f"    fix: {finding.rule.fix}")
    lines.extend(f"error: {message}" for message in errors)
    files = len({str(f.block.path) for f in findings})
    if findings:
        noun = "finding" if len(findings) == 1 else "findings"
        lines.append(f"\n{len(findings)} {noun} in {files} file{'s' if files != 1 else ''}.")
    else:
        lines.append("No leakage found.")
    return "\n".join(lines)


def as_json(findings: list[Finding], errors: list[str]) -> str:
    payload = {
        "findings": [
            {
                "code": f.code,
                "rule": f.rule.name,
                "path": str(f.block.path),
                "cell": f.block.cell,
                "line": f.line,
                "column": f.col + 1,
                "message": f.message,
                "category": f.category,
                "scope": f.scope,
                "fix": f.rule.fix,
            }
            for f in findings
        ],
        "errors": errors,
    }
    return json.dumps(payload, indent=2)


def github(findings: list[Finding], errors: list[str]) -> str:
    """GitHub Actions workflow commands, shown as annotations on the pull request."""
    lines = []
    for f in findings:
        where = f"file={f.block.path}"
        if f.block.cell is None:
            where += f",line={f.line},col={f.col + 1}"
        cell = f" (cell {f.block.cell}, line {f.line})" if f.block.cell is not None else ""
        lines.append(f"::warning {where},title={f.code} {f.rule.name}::{f.message}{cell}")
    lines.extend(f"::error ::{message}" for message in errors)
    return "\n".join(lines)
