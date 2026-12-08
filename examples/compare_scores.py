"""Run each leaky example next to its clean counterpart and compare the scores.

Run from the repository root:  python examples/compare_scores.py
"""

import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def score(script: Path) -> tuple[str, float]:
    out = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, check=True
    ).stdout.strip()
    label, value = out.rsplit(":", 1)
    return label, float(value)


def main() -> None:
    rows = []
    for leaky in sorted((HERE / "leaky").glob("*.py")):
        number = leaky.name.split("_", 1)[0]
        clean = next((HERE / "clean").glob(f"{number}_*.py"))
        label, leaky_score = score(leaky)
        _, clean_score = score(clean)
        title = re.sub(r"^\d+_", "", leaky.stem).replace("_", " ")
        rows.append((number, title, label, leaky_score, clean_score))

    print(f"{'example':<32} {'metric':<40} {'leaky':>6} {'clean':>6} {'gap':>7}")
    for number, title, label, leaky_score, clean_score in rows:
        print(
            f"{number} {title:<29} {label:<40} {leaky_score:>6.3f} {clean_score:>6.3f} "
            f"{leaky_score - clean_score:>+7.3f}"
        )


if __name__ == "__main__":
    main()
