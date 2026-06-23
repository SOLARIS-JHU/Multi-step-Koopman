#!/usr/bin/env python3
"""Generate narrow, long-horizon Allen-Cahn data with six actuators."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path


def find_repo_root(start: Path) -> Path:
    for candidate in [start.resolve(), *start.resolve().parents]:
        if (candidate / "generate_allen_cahn_dataset.py").exists():
            return candidate
    raise RuntimeError("Could not locate repository root from the current experiment path.")


EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = find_repo_root(EXP_DIR)
BASE_GENERATOR_PATH = (
    REPO_ROOT / "experiments" / "allen_cahn_narrow_actuators" / "src" / "generate_dataset.py"
)

spec = importlib.util.spec_from_file_location("narrow_actuator_generator", BASE_GENERATOR_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not load generator from {BASE_GENERATOR_PATH}")
narrow_generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(narrow_generator)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=EXP_DIR / "data" / "allen_cahn_narrow_w004_h30_m6_train.npz",
    )
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--nx", type=int, default=64)
    parser.add_argument("--n-controls", type=int, default=6)
    parser.add_argument("--n-trajectories", type=int, default=20000)
    parser.add_argument("--dt", type=float, default=0.015)
    parser.add_argument("--epsilon", type=float, default=0.04)
    parser.add_argument("--input-amp", type=float, default=0.25)
    parser.add_argument("--min-hold", type=int, default=2)
    parser.add_argument("--max-hold", type=int, default=12)
    parser.add_argument("--actuator-width", type=float, default=0.04)
    parser.add_argument("--initial-noise", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--progress-every", type=int, default=500)
    return parser.parse_args()


def main() -> int:
    narrow_generator.generate(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
