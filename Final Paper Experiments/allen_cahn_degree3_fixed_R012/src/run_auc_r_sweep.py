#!/usr/bin/env python3
"""Run early-RMS AUC sweeps for narrow H=20 Allen-Cahn with six actuators."""

from __future__ import annotations

from pathlib import Path
import sys


def find_repo_root(start: Path) -> Path:
    for candidate in [start.resolve(), *start.resolve().parents]:
        if (candidate / "generate_allen_cahn_dataset.py").exists():
            return candidate
    raise RuntimeError("Could not locate repository root from the current experiment path.")


EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = find_repo_root(EXP_DIR)
BASELINE_SRC = REPO_ROOT / "experiments" / "allen_cahn_full_grid" / "src"
sys.path.insert(0, str(BASELINE_SRC))

import run_auc_r_sweep as auc_runner  # noqa: E402


auc_runner.EXP_DIR = EXP_DIR
auc_runner.DATA_PATH = EXP_DIR / "data" / "allen_cahn_narrow_w004_h30_m6_train.npz"
auc_runner.RESULT_DIR = EXP_DIR / "results"
auc_runner.FIG_DIR = EXP_DIR / "figures"
auc_runner.MODEL_CACHE = EXP_DIR / "results" / "narrow_w004_h20_m6_ridge0p01_sliding_ms_matched_1s_models.npz"
auc_runner.OUTPUT_PREFIX = "narrow_w004_h20_m6_sliding_ms_matched_1s_ones"
auc_runner.HORIZON = 20
auc_runner.N_CONTROLS = 6
auc_runner.MULTISTEP_WINDOW_MODE = "sliding"
auc_runner.ONE_STEP_WINDOW_MODE = "matched_multistep_starts"


if __name__ == "__main__":
    auc_runner.main()
