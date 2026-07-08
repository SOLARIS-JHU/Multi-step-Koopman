#!/usr/bin/env python3
"""Reproduce the final paper experiment artifacts.

By default this regenerates final paper figures from the cached simulation
outputs included in this folder. Pass ``--full-simulation`` to rerun the
simulation/model-identification stage before rebuilding the paper figures.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TVS_DIR = ROOT / "time_varying_system"
ALLEN_CAHN_DIR = ROOT / "allen_cahn_degree3_fixed_R012"
DUFFING_DIR = ROOT / "duffing_h20"


def run(cmd: list[str], cwd: Path) -> None:
    label = "." if cwd == ROOT else str(cwd.relative_to(ROOT))
    print(f"\n[{label}] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def execute_notebook(notebook: Path) -> None:
    run(
        [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            str(notebook),
        ],
        ROOT,
    )


def reproduce_tvs(full_simulation: bool) -> None:
    if full_simulation:
        run(
            [
                sys.executable,
                "run_d4_h1_ridge_sweep.py",
                "--horizon",
                "40",
                "--mpc-steps",
                "500",
                "--v-penalty",
                "1e-2",
                "--train-trajectories",
                "900",
                "--test-trajectories",
                "240",
                "--trajectory-buffer",
                "60",
                "--seed",
                "47",
                "--case-set",
                "base",
                "--ridge-values",
                "1e-5,1e-4,1e-3,3e-3,5e-3,6e-3,7e-3,8e-3",
                "--plot-case",
                "far_below_rest_phase2",
                "--output-tag",
                "H40_R1em2_base",
            ],
            TVS_DIR,
        )
        run(
            [
                sys.executable,
                "run_d4_h1_paper_model_comparison.py",
                "--horizon",
                "40",
                "--mpc-steps",
                "500",
                "--v-penalty",
                "1e-2",
                "--train-trajectories",
                "900",
                "--test-trajectories",
                "240",
                "--trajectory-buffer",
                "60",
                "--seed",
                "47",
                "--case-set",
                "base",
                "--ridge",
                "5e-3",
                "--rls-ridge",
                "5e-3",
                "--rls-max-iter",
                "20",
                "--multistep-fit",
                "elastic-net",
                "--elastic-beta",
                "5e-3",
                "--elastic-tau",
                "1e-3",
                "--plot-case",
                "far_below_rest_phase2",
                "--output-tag",
                "H40_R1em2_rlsRidge20_elasticTau1em3",
            ],
            TVS_DIR,
        )
    execute_notebook(ROOT / "time_varying_system_final_paper.ipynb")


def reproduce_allen_cahn(full_simulation: bool) -> None:
    if full_simulation:
        run([sys.executable, "src/generate_dataset.py"], ALLEN_CAHN_DIR)
        execute_notebook(ALLEN_CAHN_DIR / "notebooks" / "allen_cahn_narrow_long_horizon_m6_fixed_R012.ipynb")
    execute_notebook(ROOT / "allen_cahn_final_paper.ipynb")


def reproduce_duffing(full_simulation: bool) -> None:
    if full_simulation:
        execute_notebook(DUFFING_DIR / "notebooks" / "duffing_experiment_implementation.ipynb")
    execute_notebook(ROOT / "duffing_final_paper.ipynb")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=("all", "tvs", "allen-cahn", "duffing"),
        default="all",
        help="Case study to reproduce.",
    )
    parser.add_argument(
        "--full-simulation",
        action="store_true",
        help="Rerun simulations/model fitting before rebuilding final figures.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cases = ("tvs", "allen-cahn", "duffing") if args.case == "all" else (args.case,)
    for case in cases:
        if case == "tvs":
            reproduce_tvs(args.full_simulation)
        elif case == "allen-cahn":
            reproduce_allen_cahn(args.full_simulation)
        elif case == "duffing":
            reproduce_duffing(args.full_simulation)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
