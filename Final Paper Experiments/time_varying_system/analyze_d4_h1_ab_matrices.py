#!/usr/bin/env python3
"""Save one-step D4 H1 A/B matrices and report A norms."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import run_experiment as exp
import run_phase_lifted_control_experiment as d4


CONTROL_MODE = "phase-lifted-control-h1"
RESULT_DIR = exp.RESULT_DIR / "d4_h1_ridge_sweep" / "H40_R1em2_base" / "one_step_ab_matrices"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def d4_feature_names() -> list[str]:
    names = ["1", *exp.STATE_NAMES]
    phase_names = []
    for h in range(1, d4.MAX_HARMONIC + 1):
        phase_names.extend([f"sin{h}", f"cos{h}"])
    names.extend(phase_names)
    for state_name in exp.STATE_NAMES:
        for phase_name in phase_names:
            names.append(f"{state_name}*{phase_name}")
    return names


def control_names() -> list[str]:
    return ["v", "v*sin1", "v*cos1"]


def fit_one_step_ab(windows: exp.WindowData, cfg: exp.Config) -> tuple[np.ndarray, np.ndarray]:
    z0 = d4.fourier_state_closure_features(windows.x0, windows.theta0)
    theta1 = exp.wrap_angle(windows.theta0 + exp.OMEGA * cfg.dt)
    z1 = d4.fourier_state_closure_features(windows.future[:, 0, :], theta1)
    u_lift = d4.lifted_control_windows(windows.theta0, windows.v[:, :1], cfg, CONTROL_MODE)
    phi = np.hstack([z0, u_lift])
    scale = 1.0 / phi.shape[0]
    theta_hat = exp.ridge_solve(scale * (phi.T @ phi), scale * (phi.T @ z1), cfg.ridge, (0,))
    p = z0.shape[1]
    a = theta_hat[:p, :].T
    b = theta_hat[p:, :].T
    return a, b


def save_matrix(path: Path, ridge: float, a: np.ndarray, b: np.ndarray, cfg: exp.Config) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        a_matrix=a,
        b_matrix=b,
        feature_names=np.array(d4_feature_names(), dtype=object),
        control_names=np.array(control_names(), dtype=object),
        ridge=ridge,
        control_mode=CONTROL_MODE,
        horizon=cfg.model_horizon,
        v_penalty=cfg.v_penalty,
        train_trajectories=cfg.train_trajectories,
        trajectory_steps=cfg.trajectory_steps,
        seed=cfg.seed,
    )


def matrix_row(ridge: float, a: np.ndarray, b: np.ndarray) -> dict:
    eigvals = np.linalg.eigvals(a)
    return {
        "ridge": ridge,
        "a_shape": str(a.shape),
        "b_shape": str(b.shape),
        "a_operator_norm_2": float(np.linalg.norm(a, ord=2)),
        "a_spectral_radius": float(np.max(np.abs(eigvals))),
        "a_frobenius_norm": float(np.linalg.norm(a, ord="fro")),
        "a_max_abs_entry": float(np.max(np.abs(a))),
        "b_operator_norm_2": float(np.linalg.norm(b, ord=2)),
        "b_frobenius_norm": float(np.linalg.norm(b, ord="fro")),
        "b_max_abs_entry": float(np.max(np.abs(b))),
    }


def write_report(rows: list[dict]) -> None:
    lines = [
        "# D4 H1 One-Step A/B Matrix Analysis",
        "",
        "- State observables: full D4 Fourier-state closure.",
        "- Control lift: `[v, v*sin(theta), v*cos(theta)]`.",
        "- These are one-step ridge models regenerated from the same seed/data setup as the H1 ridge sweep.",
        "",
        "| ridge | A shape | B shape | ||A||2 | rho(A) | max abs A | ||B||2 | max abs B |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['ridge']:.6g} | {row['a_shape']} | {row['b_shape']} | "
            f"{row['a_operator_norm_2']:.6g} | {row['a_spectral_radius']:.6g} | "
            f"{row['a_max_abs_entry']:.6g} | {row['b_operator_norm_2']:.6g} | {row['b_max_abs_entry']:.6g} |"
        )
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / "report.md").write_text("\n".join(lines) + "\n")


def parse_ridge_values(text: str) -> list[float]:
    return [float(item) for item in text.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=40)
    parser.add_argument("--v-penalty", type=float, default=1e-2)
    parser.add_argument("--train-trajectories", type=int, default=900)
    parser.add_argument("--trajectory-buffer", type=int, default=60)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--ridge-values", type=parse_ridge_values, default=parse_ridge_values("1e-3,5e-3,6e-3,7e-3"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_cfg = exp.Config(
        train_trajectories=args.train_trajectories,
        trajectory_steps=args.horizon + args.trajectory_buffer,
        model_horizon=args.horizon,
        v_penalty=args.v_penalty,
        seed=args.seed,
    )
    rng = np.random.default_rng(base_cfg.seed)
    print("Regenerating training data with the original seed...", flush=True)
    train = exp.generate_dataset(rng, base_cfg.train_trajectories, base_cfg.trajectory_steps, base_cfg.dt, base_cfg.v_train_amp)
    windows = exp.make_windows(train, base_cfg.model_horizon)
    rows = []
    for ridge in args.ridge_values:
        cfg = exp.Config(
            train_trajectories=args.train_trajectories,
            trajectory_steps=args.horizon + args.trajectory_buffer,
            model_horizon=args.horizon,
            v_penalty=args.v_penalty,
            seed=args.seed,
            ridge=ridge,
        )
        print(f"Fitting one-step A/B for ridge={ridge:g}...", flush=True)
        a, b = fit_one_step_ab(windows, cfg)
        save_matrix(RESULT_DIR / f"one_step_d4_h1_ridge_{ridge:g}.npz".replace(".", "p"), ridge, a, b, cfg)
        rows.append(matrix_row(ridge, a, b))
    write_csv(RESULT_DIR / "a_b_matrix_summary.csv", rows)
    write_report(rows)
    print(f"Wrote A/B matrices and report to {RESULT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
