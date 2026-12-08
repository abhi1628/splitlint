"""Command line interface.

python -m splitlint check PATH [PATH ...]
python -m splitlint audit TRAIN.csv TEST.csv --target COLUMN
python -m splitlint rules
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from splitlint import __version__, report
from splitlint.analyzer import analyze_blocks
from splitlint.rules import RULES
from splitlint.source import discover, load


def _codes(value: str) -> set[str]:
    return {code.strip().upper() for code in value.split(",") if code.strip()}


def run_check(args: argparse.Namespace) -> int:
    paths = discover([Path(p) for p in args.paths], args.exclude)
    findings = []
    errors = []
    for path in paths:
        if not path.exists():
            errors.append(f"{path}: no such file")
            continue
        blocks = load(path)
        errors.extend(f"{b.location(1) if b.cell else b.path}: {b.error}" for b in blocks if b.error)
        findings.extend(analyze_blocks(blocks))
    if args.select:
        findings = [f for f in findings if any(f.code.startswith(c) for c in _codes(args.select))]
    if args.ignore:
        findings = [f for f in findings if not any(f.code.startswith(c) for c in _codes(args.ignore))]

    if args.format == "json":
        print(report.as_json(findings, errors))
    elif args.format == "github":
        output = report.github(findings, errors)
        if output:
            print(output)
    else:
        print(report.text(findings, errors, show_fix=not args.no_fix))
    if errors and not findings:
        return 2
    return 1 if findings else 0


def _read_table(path: str):
    import pandas as pd

    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def run_audit(args: argparse.Namespace) -> int:
    from splitlint.audit import audit

    train = _read_table(args.train)
    test = _read_table(args.test)
    try:
        result = audit(
            train,
            test,
            target=args.target,
            group=args.group,
            time=args.time,
            drop=args.drop,
            threshold=args.threshold,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.format == "json":
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(result.to_text(Path(args.train).name, Path(args.test).name))
    return 1 if result.warnings else 0


def run_rules(_: argparse.Namespace) -> int:
    for rule in RULES.values():
        print(f"{rule.code}  {rule.name}")
        print(f"       {rule.summary}")
        print(f"       fix: {rule.fix}\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="splitlint",
        description="Find data leakage between training and test data in ML code and datasets.",
    )
    parser.add_argument("--version", action="version", version=f"splitlint {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="scan .py and .ipynb files for leaky code")
    check.add_argument("paths", nargs="+", help="files or directories")
    check.add_argument("--format", choices=["text", "json", "github"], default="text")
    check.add_argument("--select", help="only these rule codes or prefixes, e.g. SL1,SL201")
    check.add_argument("--ignore", help="skip these rule codes or prefixes")
    check.add_argument("--exclude", action="append", default=[], help="glob of paths to skip")
    check.add_argument("--no-fix", action="store_true", help="do not print fix hints")
    check.set_defaults(func=run_check)

    aud = sub.add_parser("audit", help="check a train/test pair of CSV or Parquet files")
    aud.add_argument("train")
    aud.add_argument("test")
    aud.add_argument("--target", required=True, help="name of the target column")
    aud.add_argument("--group", help="column whose values must not appear in both sets")
    aud.add_argument("--time", help="timestamp column; test rows should be newer than train")
    aud.add_argument("--drop", action="append", default=[], help="column to leave out")
    aud.add_argument(
        "--threshold",
        type=float,
        default=0.95,
        help="flag a single feature whose AUC or R2 reaches this value (default 0.95)",
    )
    aud.add_argument("--format", choices=["text", "json"], default="text")
    aud.set_defaults(func=run_audit)

    rules = sub.add_parser("rules", help="list the static rules")
    rules.set_defaults(func=run_rules)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
