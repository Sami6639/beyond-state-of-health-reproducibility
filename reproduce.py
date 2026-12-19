"""Rebuild the article and supplementary estimates from the seven original inputs."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="directory of original input files")
    args = parser.parse_args()
    raw = args.inputs.resolve(strict=True)
    if not __debug__ or sys.flags.optimize or not raw.is_dir():
        parser.error("Provide an input directory and keep assertions enabled.")
    for name, extra in [
        ("analysis/run.py", []),
        ("conditional.py", []),
        ("analysis/sensitivity.py", [ROOT / "results/paired_detail.csv"]),
        ("verify_methods.py", [ROOT, "--out", ROOT / "results/methods"]),
        ("check_findings.py", [ROOT, "--out", ROOT / "results/findings"]),
    ]:
        print(f"Running {name}", flush=True)
        subprocess.run([sys.executable, ROOT / name, raw, *extra], cwd=ROOT, check=True)
    subprocess.run(
        [sys.executable, "figures.py", raw / "survey.zip"],
        cwd=ROOT / "analysis",
        check=True,
    )
    print("All stages passed. See analysis/results, analysis/fig and results.")


if __name__ == "__main__":
    main()
