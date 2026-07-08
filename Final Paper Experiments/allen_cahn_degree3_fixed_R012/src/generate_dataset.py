#!/usr/bin/env python3
"""Generate narrow, long-horizon Allen-Cahn data with six actuators."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np


EXP_DIR = Path(__file__).resolve().parents[1]


def periodic_laplacian_matrix(nx: int, dx: float) -> np.ndarray:
    lap = np.zeros((nx, nx), dtype=float)
    for i in range(nx):
        lap[i, i] = -2.0
        lap[i, (i - 1) % nx] = 1.0
        lap[i, (i + 1) % nx] = 1.0
    return lap / (dx * dx)


def gaussian_actuator_profiles(
    grid: np.ndarray,
    n_actuators: int,
    width: float,
) -> tuple[np.ndarray, np.ndarray]:
    centers = np.linspace(0.0, 1.0, n_actuators, endpoint=False)
    profiles = []
    for center in centers:
        distance = np.minimum(np.abs(grid - center), 1.0 - np.abs(grid - center))
        profile = np.exp(-0.5 * (distance / width) ** 2)
        profile = profile / (np.linalg.norm(profile) + 1e-12)
        profiles.append(profile)
    return np.column_stack(profiles), centers


def allen_cahn_rhs(
    state: np.ndarray,
    control: np.ndarray,
    lap: np.ndarray,
    actuators: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    source = actuators @ np.asarray(control, dtype=float).reshape(-1)
    return epsilon**2 * (state @ lap.T) + state - state**3 + source


def rk4_step(
    state: np.ndarray,
    control: np.ndarray,
    dt: float,
    lap: np.ndarray,
    actuators: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    k1 = allen_cahn_rhs(state, control, lap, actuators, epsilon)
    k2 = allen_cahn_rhs(state + 0.5 * dt * k1, control, lap, actuators, epsilon)
    k3 = allen_cahn_rhs(state + 0.5 * dt * k2, control, lap, actuators, epsilon)
    k4 = allen_cahn_rhs(state + dt * k3, control, lap, actuators, epsilon)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def make_prbs_controls(
    length: int,
    n_controls: int,
    amp: float,
    rng: np.random.Generator,
    min_hold: int,
    max_hold: int,
) -> np.ndarray:
    values = np.empty((n_controls, length), dtype=float)
    for channel in range(n_controls):
        t = 0
        while t < length:
            hold = int(rng.integers(min_hold, max_hold + 1))
            value = amp if rng.random() < 0.5 else -amp
            values[channel, t : t + hold] = value
            t += hold
    return values[:, :length]


def random_initial_condition(
    grid: np.ndarray,
    rng: np.random.Generator,
    noise_scale: float = 0.0,
) -> np.ndarray:
    coeffs = rng.normal(scale=[0.55, 0.35, 0.22, 0.14], size=4)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=4)
    state = np.zeros_like(grid)
    for mode, (coef, phase) in enumerate(zip(coeffs, phases), start=1):
        state += coef * np.sin(2.0 * np.pi * mode * grid + phase)
    if noise_scale > 0:
        state += noise_scale * rng.normal(size=grid.shape)
    return np.clip(state, -1.15, 1.15)


def generate(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    grid = np.linspace(0.0, 1.0, args.nx, endpoint=False)
    lap = periodic_laplacian_matrix(args.nx, 1.0 / args.nx)
    actuators, actuator_centers = gaussian_actuator_profiles(
        grid,
        args.n_controls,
        args.actuator_width,
    )

    x_data = np.zeros((args.n_trajectories, args.nx, args.horizon), dtype=float)
    y_data = np.zeros_like(x_data)
    u_data = np.zeros((args.n_trajectories, args.n_controls, args.horizon), dtype=float)

    start = time.perf_counter()
    for traj in range(args.n_trajectories):
        state = random_initial_condition(grid, rng, args.initial_noise)
        u_seq = make_prbs_controls(
            args.horizon,
            args.n_controls,
            args.input_amp,
            rng,
            args.min_hold,
            args.max_hold,
        )
        for k in range(args.horizon):
            x_data[traj, :, k] = state
            u_data[traj, :, k] = u_seq[:, k]
            state = rk4_step(state, u_seq[:, k], args.dt, lap, actuators, args.epsilon)
            y_data[traj, :, k] = state

        if args.progress_every > 0 and (traj + 1) % args.progress_every == 0:
            elapsed = time.perf_counter() - start
            print(f"generated {traj + 1}/{args.n_trajectories} trajectories in {elapsed:.1f}s")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        X=x_data,
        Y=y_data,
        U=u_data,
        grid=grid,
        actuators=actuators,
        actuator_centers=actuator_centers,
        dt=args.dt,
        epsilon=args.epsilon,
        nx=args.nx,
        horizon=args.horizon,
        n_controls=args.n_controls,
        input_amp=args.input_amp,
        min_hold=args.min_hold,
        max_hold=args.max_hold,
        actuator_width=args.actuator_width,
        initial_noise=args.initial_noise,
        seed=args.seed,
    )
    print(f"Saved {args.output}")
    print(f"X={x_data.shape}, Y={y_data.shape}, U={u_data.shape}")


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
    generate(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
