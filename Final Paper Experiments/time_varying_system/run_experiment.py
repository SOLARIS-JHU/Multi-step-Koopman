#!/usr/bin/env python3
"""Run one-step and direct multi-step MPC on a time-varying ODE.

The controlled system is

    y''' + 3 y'' + 2 y' + (6 + sin(5t)) y
      = 5 u' + (5 + 2 cos(2.5t)) u.

We use x = [y, ydot, yddot, u], theta = 2.5 t, and v = du/dt as the
optimized control input.  Direct multi-step ridge and elastic-net fits are
causal by horizon block: the k-th predicted state uses only v_0, ..., v_k.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import itertools
import math
import os
from pathlib import Path
import time

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parent / ".matplotlib"),
)
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np


EXP_DIR = Path(__file__).resolve().parent
# Roots that the other experiment modules build their own paths on
# (e.g. ``exp.RESULT_DIR / "d4_h1_ridge_sweep"``); do not repoint these.
RESULT_DIR = EXP_DIR / "results"
FIG_DIR = EXP_DIR / "figures"
# This script's own (D0-D3 baseline) outputs live in dedicated subfolders.
BASELINE_RESULT_DIR = RESULT_DIR / "d0_d3_baseline"
BASELINE_FIG_DIR = FIG_DIR / "d0_d3_baseline"

OMEGA = 2.5
NX = 4
STATE_NAMES = ("y", "ydot", "yddot", "u")
MODEL_NAMES = ("one-step", "multi-step ridge", "multi-step elastic-net")


@dataclass(frozen=True)
class Config:
    dt: float = 0.02
    train_trajectories: int = 900
    test_trajectories: int = 240
    trajectory_steps: int = 100
    model_horizon: int = 40
    mpc_steps: int = 500
    closed_loop_cases: int = 6
    ridge: float = 1e-5
    elastic_beta: float = 1e-5
    elastic_tau: float = 2e-4
    elastic_max_iter: int = 600
    elastic_tol: float = 1e-7
    v_train_amp: float = 1.5
    v_bound: float = 3.0
    v_penalty: float = 0.01
    move_penalty: float = 0.002
    seed: int = 47


@dataclass
class Dataset:
    x: np.ndarray
    theta: np.ndarray
    v: np.ndarray


@dataclass
class WindowData:
    x0: np.ndarray
    theta0: np.ndarray
    v: np.ndarray
    future: np.ndarray


@dataclass
class Model:
    e: np.ndarray
    f: np.ndarray
    meta: dict


def rhs(x: np.ndarray, theta: float, v: float) -> np.ndarray:
    y, ydot, yddot, u = x
    return np.array(
        [
            ydot,
            yddot,
            -3.0 * yddot
            - 2.0 * ydot
            - (6.0 + math.sin(2.0 * theta)) * y
            + 5.0 * v
            + (5.0 + 2.0 * math.cos(theta)) * u,
            v,
        ],
        dtype=float,
    )


def rk4_step(x: np.ndarray, theta: float, v: float, dt: float) -> tuple[np.ndarray, float]:
    k1 = rhs(x, theta, v)
    k2 = rhs(x + 0.5 * dt * k1, theta + 0.5 * OMEGA * dt, v)
    k3 = rhs(x + 0.5 * dt * k2, theta + 0.5 * OMEGA * dt, v)
    k4 = rhs(x + dt * k3, theta + OMEGA * dt, v)
    x_next = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    theta_next = wrap_angle(theta + OMEGA * dt)
    return x_next, theta_next


def wrap_angle(theta: np.ndarray | float) -> np.ndarray | float:
    return np.mod(theta, 2.0 * np.pi)


def make_held_prbs(
    rng: np.random.Generator,
    steps: int,
    amp: float,
    min_hold: int = 2,
    max_hold: int = 9,
) -> np.ndarray:
    values = np.zeros(steps, dtype=float)
    k = 0
    while k < steps:
        hold = int(rng.integers(min_hold, max_hold + 1))
        val = float(rng.uniform(-amp, amp))
        values[k : min(steps, k + hold)] = val
        k += hold
    return values


def sample_initial_state(rng: np.random.Generator) -> np.ndarray:
    return np.array(
        [
            rng.uniform(-1.2, 1.2),
            rng.uniform(-0.8, 0.8),
            rng.uniform(-0.8, 0.8),
            rng.uniform(-0.4, 0.4),
        ],
        dtype=float,
    )


def generate_dataset(
    rng: np.random.Generator,
    n_trajectories: int,
    steps: int,
    dt: float,
    v_amp: float,
) -> Dataset:
    x_data = np.zeros((n_trajectories, steps + 1, NX), dtype=float)
    theta_data = np.zeros((n_trajectories, steps + 1), dtype=float)
    v_data = np.zeros((n_trajectories, steps), dtype=float)
    for traj in range(n_trajectories):
        x = sample_initial_state(rng)
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        v_seq = make_held_prbs(rng, steps, v_amp)
        x_data[traj, 0] = x
        theta_data[traj, 0] = theta
        v_data[traj] = v_seq
        for k, v in enumerate(v_seq):
            x, theta = rk4_step(x, theta, float(v), dt)
            x_data[traj, k + 1] = x
            theta_data[traj, k + 1] = theta
    return Dataset(x=x_data, theta=theta_data, v=v_data)


def make_windows(data: Dataset, horizon: int) -> WindowData:
    n_traj, steps_plus_one, _ = data.x.shape
    steps = steps_plus_one - 1
    starts = steps - horizon + 1
    x0 = np.zeros((n_traj * starts, NX), dtype=float)
    theta0 = np.zeros(n_traj * starts, dtype=float)
    v = np.zeros((n_traj * starts, horizon), dtype=float)
    future = np.zeros((n_traj * starts, horizon, NX), dtype=float)
    row = 0
    for traj in range(n_traj):
        for start in range(starts):
            x0[row] = data.x[traj, start]
            theta0[row] = data.theta[traj, start]
            v[row] = data.v[traj, start : start + horizon]
            future[row] = data.x[traj, start + 1 : start + horizon + 1]
            row += 1
    return WindowData(x0=x0, theta0=theta0, v=v, future=future)


def phase_features(theta: np.ndarray) -> np.ndarray:
    theta = np.asarray(theta, dtype=float).reshape(-1)
    return np.column_stack(
        [
            np.sin(theta),
            np.cos(theta),
            np.sin(2.0 * theta),
            np.cos(2.0 * theta),
        ]
    )


def d0_features(x: np.ndarray, theta: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.hstack([np.ones((x.shape[0], 1)), x, phase_features(theta)])


def d1_features(x: np.ndarray, theta: np.ndarray) -> np.ndarray:
    base = d0_features(x, theta)
    theta = np.asarray(theta, dtype=float).reshape(-1)
    y = x[:, 0]
    u = x[:, 3]
    return np.column_stack([base, np.sin(2.0 * theta) * y, np.cos(theta) * u])


def d2_features(x: np.ndarray, theta: np.ndarray) -> np.ndarray:
    base = d1_features(x, theta)
    squares = x**2
    cubes = x**3
    products = np.column_stack([x[:, i] * x[:, j] for i, j in itertools.combinations(range(NX), 2)])
    return np.hstack([base, squares, cubes, products])


def legendre_1d(values: np.ndarray, degree: int) -> np.ndarray:
    values = np.asarray(values, dtype=float).reshape(-1)
    out = np.zeros((values.size, degree + 1), dtype=float)
    out[:, 0] = 1.0
    if degree == 0:
        return out
    out[:, 1] = values
    for n in range(1, degree):
        out[:, n + 1] = ((2 * n + 1) * values * out[:, n] - n * out[:, n - 1]) / (n + 1)
    return out


def total_degree_indices(n_vars: int, degree: int) -> list[tuple[int, ...]]:
    indices: list[tuple[int, ...]] = []
    for powers in itertools.product(range(degree + 1), repeat=n_vars):
        if sum(powers) <= degree:
            indices.append(tuple(int(p) for p in powers))
    return indices


LEGENDRE_BOX_MIN = np.array([-2.0, -2.0, -2.5, -1.5], dtype=float)
LEGENDRE_BOX_MAX = np.array([2.0, 2.0, 2.5, 1.5], dtype=float)
LEGENDRE_POWERS = total_degree_indices(NX, 3)


def d3_features(x: np.ndarray, theta: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    center = 0.5 * (LEGENDRE_BOX_MIN + LEGENDRE_BOX_MAX)
    scale = 0.5 * (LEGENDRE_BOX_MAX - LEGENDRE_BOX_MIN)
    x_scaled = np.clip((x - center) / scale, -1.25, 1.25)
    leg_by_dim = [legendre_1d(x_scaled[:, j], 3) for j in range(NX)]
    leg_terms = []
    for powers in LEGENDRE_POWERS:
        col = np.ones(x.shape[0], dtype=float)
        for dim, power in enumerate(powers):
            col *= leg_by_dim[dim][:, power]
        leg_terms.append(col)
    leg = np.column_stack(leg_terms)
    phase = np.hstack([np.ones((x.shape[0], 1)), phase_features(theta)])
    tensor = np.hstack([leg * phase[:, j : j + 1] for j in range(phase.shape[1])])
    return np.hstack([np.ones((x.shape[0], 1)), x, tensor])


FEATURES = {
    "D0": d0_features,
    "D1": d1_features,
    "D2": d2_features,
    "D3": d3_features,
}


def decoder_matrix(p: int) -> np.ndarray:
    c = np.zeros((NX, p), dtype=float)
    c[:, 1 : 1 + NX] = np.eye(NX)
    return c


def ridge_solve(gram: np.ndarray, rhs_mat: np.ndarray, beta: float, unpenalized: tuple[int, ...]) -> np.ndarray:
    reg = beta * np.eye(gram.shape[0], dtype=float)
    for col in unpenalized:
        if col < reg.shape[0]:
            reg[col, col] = 0.0
    lhs = gram + reg
    try:
        return np.linalg.solve(lhs, rhs_mat)
    except np.linalg.LinAlgError:
        jitter = max(beta, 1e-10)
        return np.linalg.solve(lhs + jitter * np.eye(lhs.shape[0]), rhs_mat)


def fit_one_step(windows: WindowData, feature_fn, cfg: Config) -> Model:
    z0 = feature_fn(windows.x0, windows.theta0)
    theta1 = wrap_angle(windows.theta0 + OMEGA * cfg.dt)
    z1 = feature_fn(windows.future[:, 0, :], theta1)
    phi = np.hstack([z0, windows.v[:, :1]])
    scale = 1.0 / phi.shape[0]
    theta_hat = ridge_solve(scale * (phi.T @ phi), scale * (phi.T @ z1), cfg.ridge, (0,))
    p = z0.shape[1]
    a = theta_hat[:p, :].T
    b = theta_hat[p:, :].T
    c = decoder_matrix(p)
    e = np.zeros((cfg.model_horizon * NX, p), dtype=float)
    f = np.zeros((cfg.model_horizon * NX, cfg.model_horizon), dtype=float)
    a_power = np.eye(p)
    for k in range(cfg.model_horizon):
        a_power = a @ a_power
        e[k * NX : (k + 1) * NX] = c @ a_power
        for j in range(k + 1):
            a_between = np.linalg.matrix_power(a, k - j)
            f[k * NX : (k + 1) * NX, j : j + 1] = c @ a_between @ b
    return Model(e=e, f=f, meta={"observable_dim": p})


def normal_equations_for_multistep(
    windows: WindowData,
    feature_fn,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    z0 = feature_fn(windows.x0, windows.theta0)
    phi_full = np.hstack([z0, windows.v[:, :horizon]])
    targets = windows.future[:, :horizon, :].reshape(windows.future.shape[0], horizon * NX)
    scale = 1.0 / phi_full.shape[0]
    return scale * (phi_full.T @ phi_full), scale * (phi_full.T @ targets), z0.shape[1]


def fit_multistep_ridge(windows: WindowData, feature_fn, cfg: Config) -> Model:
    gram_full, rhs_full, p = normal_equations_for_multistep(windows, feature_fn, cfg.model_horizon)
    e = np.zeros((cfg.model_horizon * NX, p), dtype=float)
    f = np.zeros((cfg.model_horizon * NX, cfg.model_horizon), dtype=float)
    for k in range(cfg.model_horizon):
        cols = np.r_[np.arange(p), p + np.arange(k + 1)]
        target_cols = slice(k * NX, (k + 1) * NX)
        theta = ridge_solve(
            gram_full[np.ix_(cols, cols)],
            rhs_full[cols, target_cols],
            cfg.ridge,
            (0,),
        )
        e[k * NX : (k + 1) * NX] = theta[:p, :].T
        f[k * NX : (k + 1) * NX, : k + 1] = theta[p:, :].T
    return Model(e=e, f=f, meta={"observable_dim": p})


def soft_threshold(values: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.maximum(np.abs(values) - threshold, 0.0)


def elastic_net_solve(
    gram: np.ndarray,
    rhs_mat: np.ndarray,
    beta: float,
    tau: float,
    max_iter: int,
    tol: float,
    l1_weights: np.ndarray,
    l2_unpenalized: tuple[int, ...] = (0,),
) -> tuple[np.ndarray, dict]:
    theta = ridge_solve(gram, rhs_mat, beta, l2_unpenalized)
    l2 = beta * np.ones(gram.shape[0], dtype=float)
    for col in l2_unpenalized:
        if col < l2.size:
            l2[col] = 0.0
    smooth = gram + np.diag(l2)
    lipschitz = 2.0 * max(float(np.linalg.eigvalsh(smooth).max()), 1e-12)
    step = 1.0 / lipschitz
    thresh = step * tau * l1_weights[:, None]
    last_delta = np.inf
    for iteration in range(1, max_iter + 1):
        grad = 2.0 * (gram @ theta - rhs_mat + l2[:, None] * theta)
        theta_next = soft_threshold(theta - step * grad, thresh)
        last_delta = float(np.linalg.norm(theta_next - theta) / max(1.0, np.linalg.norm(theta)))
        theta = theta_next
        if last_delta < tol:
            break
    return theta, {"iterations": iteration, "relative_delta": last_delta}


def fit_multistep_elastic_net(windows: WindowData, feature_fn, cfg: Config) -> Model:
    gram_full, rhs_full, p = normal_equations_for_multistep(windows, feature_fn, cfg.model_horizon)
    e = np.zeros((cfg.model_horizon * NX, p), dtype=float)
    f = np.zeros((cfg.model_horizon * NX, cfg.model_horizon), dtype=float)
    iterations = []
    for k in range(cfg.model_horizon):
        cols = np.r_[np.arange(p), p + np.arange(k + 1)]
        target_cols = slice(k * NX, (k + 1) * NX)
        l1_weights = np.zeros(cols.size, dtype=float)
        l1_weights[:p] = 1.0
        l1_weights[: 1 + NX] = 0.0
        theta, info = elastic_net_solve(
            gram_full[np.ix_(cols, cols)],
            rhs_full[cols, target_cols],
            cfg.elastic_beta,
            cfg.elastic_tau,
            cfg.elastic_max_iter,
            cfg.elastic_tol,
            l1_weights,
            (0,),
        )
        iterations.append(info["iterations"])
        e[k * NX : (k + 1) * NX] = theta[:p, :].T
        f[k * NX : (k + 1) * NX, : k + 1] = theta[p:, :].T
    active = np.max(np.abs(e), axis=0) > 1e-8
    return Model(
        e=e,
        f=f,
        meta={
            "observable_dim": p,
            "active_observables": int(np.count_nonzero(active)),
            "iterations_mean": float(np.mean(iterations)),
            "iterations_max": int(np.max(iterations)),
        },
    )


def predict(model: Model, feature_fn, x0: np.ndarray, theta0: np.ndarray, v_plan: np.ndarray) -> np.ndarray:
    z = feature_fn(x0, theta0)
    flat = z @ model.e.T + v_plan @ model.f.T
    return flat.reshape(x0.shape[0], -1, NX)


def prediction_metrics(
    models: dict[str, Model],
    feature_fn,
    windows: WindowData,
    dict_name: str,
    horizons: tuple[int, ...],
) -> list[dict]:
    rows = []
    horizons = tuple(h for h in horizons if h <= next(iter(models.values())).e.shape[0] // NX)
    for model_name, model in models.items():
        pred = predict(model, feature_fn, windows.x0, windows.theta0, windows.v)
        err = pred - windows.future[:, : pred.shape[1], :]
        for horizon in horizons:
            hidx = horizon - 1
            rows.append(
                {
                    "dictionary": dict_name,
                    "model": model_name,
                    "horizon": horizon,
                    "state_rmse": float(np.sqrt(np.mean(err[:, hidx, :] ** 2))),
                    "y_rmse": float(np.sqrt(np.mean(err[:, hidx, 0] ** 2))),
                    "u_rmse": float(np.sqrt(np.mean(err[:, hidx, 3] ** 2))),
                }
            )
    return rows


def difference_penalty_matrix(horizon: int) -> np.ndarray:
    if horizon <= 1:
        return np.zeros((0, horizon), dtype=float)
    d = np.zeros((horizon - 1, horizon), dtype=float)
    for k in range(horizon - 1):
        d[k, k] = -1.0
        d[k, k + 1] = 1.0
    return d


def build_qp_cache(model: Model, cfg: Config) -> tuple[np.ndarray, float, np.ndarray]:
    state_weights_one = np.array([1.0, 0.04, 0.02, 0.0], dtype=float)
    weights = np.tile(state_weights_one, cfg.model_horizon)
    fw = model.f * weights[:, None]
    gmat = model.f.T @ fw + cfg.v_penalty * np.eye(cfg.model_horizon)
    if cfg.move_penalty > 0.0:
        d = difference_penalty_matrix(cfg.model_horizon)
        gmat += cfg.move_penalty * (d.T @ d)
    gmat = 0.5 * (gmat + gmat.T)
    lipschitz = 2.0 * max(float(np.linalg.eigvalsh(gmat).max()), 1e-12)
    return gmat, 1.0 / lipschitz, weights


def solve_box_qp(
    gmat: np.ndarray,
    hvec: np.ndarray,
    step: float,
    bound: float,
    warm: np.ndarray | None,
    max_iter: int = 500,
    tol: float = 1e-7,
) -> np.ndarray:
    if warm is None:
        uvec = np.zeros_like(hvec)
    else:
        uvec = np.clip(warm.copy(), -bound, bound)
    yvec = uvec.copy()
    tval = 1.0
    for _ in range(max_iter):
        grad = 2.0 * (gmat @ yvec + hvec)
        next_u = np.clip(yvec - step * grad, -bound, bound)
        if np.linalg.norm(next_u - uvec) <= tol * max(1.0, np.linalg.norm(uvec)):
            return next_u
        next_t = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tval * tval))
        yvec = next_u + ((tval - 1.0) / next_t) * (next_u - uvec)
        uvec = next_u
        tval = next_t
    return uvec


def shifted_warm(v_plan: np.ndarray | None) -> np.ndarray | None:
    if v_plan is None:
        return None
    return np.r_[v_plan[1:], v_plan[-1]]


def run_closed_loop(
    model: Model,
    feature_fn,
    x0: np.ndarray,
    theta0: float,
    cfg: Config,
) -> dict[str, np.ndarray]:
    x = x0.copy()
    theta = float(theta0)
    times = np.arange(cfg.mpc_steps + 1) * cfg.dt
    states = np.zeros((cfg.mpc_steps + 1, NX), dtype=float)
    phases = np.zeros(cfg.mpc_steps + 1, dtype=float)
    controls = np.zeros(cfg.mpc_steps, dtype=float)
    states[0] = x
    phases[0] = theta
    gmat, qstep, weights = build_qp_cache(model, cfg)
    target_one = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    target = np.tile(target_one, cfg.model_horizon)
    warm = None
    for k in range(cfg.mpc_steps):
        z = feature_fn(x.reshape(1, -1), np.array([theta])).reshape(-1)
        offset = model.e @ z - target
        hvec = model.f.T @ (weights * offset)
        v_plan = solve_box_qp(gmat, hvec, qstep, cfg.v_bound, warm)
        warm = shifted_warm(v_plan)
        controls[k] = float(v_plan[0])
        x, theta = rk4_step(x, theta, controls[k], cfg.dt)
        states[k + 1] = x
        phases[k + 1] = theta
    return {"time": times, "states": states, "theta": phases, "v": controls}


def closed_loop_initial_conditions(cfg: Config) -> list[tuple[np.ndarray, float]]:
    rng = np.random.default_rng(cfg.seed + 1000)
    cases = [(np.array([0.80, -0.25, 0.0, -0.22], dtype=float), 0.0)]
    while len(cases) < cfg.closed_loop_cases:
        cases.append((sample_initial_state(rng), float(rng.uniform(0.0, 2.0 * np.pi))))
    return cases


def closed_loop_metrics(
    all_rollouts: dict[tuple[str, str, int], dict[str, np.ndarray]],
    cfg: Config,
) -> list[dict]:
    rows = []
    for (dict_name, model_name, case_idx), rollout in all_rollouts.items():
        states = rollout["states"]
        v = rollout["v"]
        y_err = states[:, 0] - 1.0
        rows.append(
            {
                "dictionary": dict_name,
                "model": model_name,
                "case": case_idx,
                "mean_abs_y_error": float(np.mean(np.abs(y_err))),
                "rms_y_error": float(np.sqrt(np.mean(y_err**2))),
                "final_abs_y_error": float(abs(y_err[-1])),
                "mean_abs_v": float(np.mean(np.abs(v))),
                "max_abs_v": float(np.max(np.abs(v))),
                "mean_abs_u": float(np.mean(np.abs(states[:, 3]))),
                "final_u": float(states[-1, 3]),
                "steps": cfg.mpc_steps,
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_rollouts(
    all_rollouts: dict[tuple[str, str, int], dict[str, np.ndarray]],
    dict_names: list[str],
    case_idx: int = 0,
) -> None:
    colors = {
        "one-step": "#3366aa",
        "multi-step ridge": "#bb4433",
        "multi-step elastic-net": "#228855",
    }
    BASELINE_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for dict_name in dict_names:
        fig, axes = plt.subplots(3, 1, figsize=(8.0, 7.4), dpi=180, sharex=True)
        for model_name in MODEL_NAMES:
            rollout = all_rollouts[(dict_name, model_name, case_idx)]
            time = rollout["time"]
            states = rollout["states"]
            v = rollout["v"]
            axes[0].plot(time, states[:, 0], lw=2.0, color=colors[model_name], label=model_name)
            axes[1].plot(time, states[:, 3], lw=2.0, color=colors[model_name], label=model_name)
            axes[2].plot(time[:-1], np.abs(v), lw=2.0, color=colors[model_name], label=model_name)
        axes[0].axhline(1.0, color="0.2", lw=1.0, ls="--")
        axes[0].set_ylabel("y")
        axes[1].set_ylabel("u")
        axes[2].set_ylabel("|v| = |du/dt|")
        axes[2].set_xlabel("time")
        axes[0].set_title(f"{dict_name}: controlled trajectory, case {case_idx}")
        for ax in axes:
            ax.grid(True, alpha=0.3)
        axes[0].legend(frameon=False, ncols=3, fontsize=8)
        fig.tight_layout()
        fig.savefig(BASELINE_FIG_DIR / f"{dict_name.lower()}_controlled_trajectory_case{case_idx}.png", bbox_inches="tight")
        plt.close(fig)


def summarize_closed_loop(rows: list[dict]) -> list[dict]:
    summary = []
    keys = sorted({(row["dictionary"], row["model"]) for row in rows})
    for dict_name, model_name in keys:
        subset = [row for row in rows if row["dictionary"] == dict_name and row["model"] == model_name]
        summary.append(
            {
                "dictionary": dict_name,
                "model": model_name,
                "cases": len(subset),
                "mean_rms_y_error": float(np.mean([row["rms_y_error"] for row in subset])),
                "median_rms_y_error": float(np.median([row["rms_y_error"] for row in subset])),
                "mean_final_abs_y_error": float(np.mean([row["final_abs_y_error"] for row in subset])),
                "mean_abs_v": float(np.mean([row["mean_abs_v"] for row in subset])),
                "mean_abs_u": float(np.mean([row["mean_abs_u"] for row in subset])),
            }
        )
    return summary


def write_report(
    cfg: Config,
    pred_rows: list[dict],
    closed_summary: list[dict],
    model_meta: dict[tuple[str, str], dict],
) -> None:
    lines = [
        "# Time-Varying System Experiment Report",
        "",
        f"- `dt`: {cfg.dt}",
        f"- training trajectories: {cfg.train_trajectories}",
        f"- test trajectories: {cfg.test_trajectories}",
        f"- trajectory steps: {cfg.trajectory_steps}",
        f"- model/MPC horizon: {cfg.model_horizon}",
        f"- closed-loop steps: {cfg.mpc_steps}",
        f"- control penalty `R`: {cfg.v_penalty:g}",
        f"- ridge beta: {cfg.ridge:g}",
        f"- elastic-net beta/tau: {cfg.elastic_beta:g} / {cfg.elastic_tau:g}",
        "",
        "## Observable Counts",
        "",
        "| dictionary | model | observable dim | active elastic-net observables |",
        "|---|---:|---:|---:|",
    ]
    for (dict_name, model_name), meta in sorted(model_meta.items()):
        if model_name != "multi-step elastic-net":
            continue
        lines.append(
            f"| {dict_name} | {model_name} | {meta.get('observable_dim')} | "
            f"{meta.get('active_observables', '')} |"
        )
    lines.extend(
        [
            "",
            f"## Prediction RMSE at Horizon {cfg.model_horizon}",
            "",
            "| dictionary | model | state RMSE | y RMSE | u RMSE |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in pred_rows:
        if row["horizon"] == cfg.model_horizon:
            lines.append(
                f"| {row['dictionary']} | {row['model']} | {row['state_rmse']:.6g} | "
                f"{row['y_rmse']:.6g} | {row['u_rmse']:.6g} |"
            )
    lines.extend(
        [
            "",
            "## Closed-Loop Summary",
            "",
            "| dictionary | model | mean RMS y error | mean final | mean abs v | mean abs u |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in closed_summary:
        lines.append(
            f"| {row['dictionary']} | {row['model']} | {row['mean_rms_y_error']:.6g} | "
            f"{row['mean_final_abs_y_error']:.6g} | {row['mean_abs_v']:.6g} | "
            f"{row['mean_abs_u']:.6g} |"
        )
    lines.extend(
        [
            "",
            "## Plots",
            "",
            "Controlled trajectory plots are in `figures/d0_d3_baseline/*_controlled_trajectory_case0.png`.",
        ]
    )
    (BASELINE_RESULT_DIR / "report.md").write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-trajectories", type=int, default=Config.train_trajectories)
    parser.add_argument("--test-trajectories", type=int, default=Config.test_trajectories)
    parser.add_argument("--trajectory-steps", type=int, default=Config.trajectory_steps)
    parser.add_argument("--horizon", type=int, default=Config.model_horizon)
    parser.add_argument("--mpc-steps", type=int, default=Config.mpc_steps)
    parser.add_argument("--closed-loop-cases", type=int, default=Config.closed_loop_cases)
    parser.add_argument("--v-penalty", type=float, default=Config.v_penalty)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--dictionaries", nargs="+", default=["D0", "D1", "D2", "D3"], choices=sorted(FEATURES))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = Config(
        train_trajectories=args.train_trajectories,
        test_trajectories=args.test_trajectories,
        trajectory_steps=args.trajectory_steps,
        model_horizon=args.horizon,
        mpc_steps=args.mpc_steps,
        closed_loop_cases=args.closed_loop_cases,
        v_penalty=args.v_penalty,
        seed=args.seed,
    )
    BASELINE_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    BASELINE_FIG_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)

    start = time.perf_counter()
    print("Generating datasets...")
    train = generate_dataset(rng, cfg.train_trajectories, cfg.trajectory_steps, cfg.dt, cfg.v_train_amp)
    test = generate_dataset(rng, cfg.test_trajectories, cfg.trajectory_steps, cfg.dt, cfg.v_train_amp)
    train_windows = make_windows(train, cfg.model_horizon)
    test_windows = make_windows(test, cfg.model_horizon)
    print(f"Training windows: {train_windows.x0.shape[0]}, test windows: {test_windows.x0.shape[0]}")

    pred_rows: list[dict] = []
    all_rollouts: dict[tuple[str, str, int], dict[str, np.ndarray]] = {}
    model_meta: dict[tuple[str, str], dict] = {}
    initial_conditions = closed_loop_initial_conditions(cfg)

    for dict_name in args.dictionaries:
        feature_fn = FEATURES[dict_name]
        print(f"\nFitting {dict_name}...")
        fit_start = time.perf_counter()
        one = fit_one_step(train_windows, feature_fn, cfg)
        ridge = fit_multistep_ridge(train_windows, feature_fn, cfg)
        elastic = fit_multistep_elastic_net(train_windows, feature_fn, cfg)
        models = {
            "one-step": one,
            "multi-step ridge": ridge,
            "multi-step elastic-net": elastic,
        }
        for model_name, model in models.items():
            model_meta[(dict_name, model_name)] = model.meta
        print(f"{dict_name} fit time: {time.perf_counter() - fit_start:.1f}s")
        pred_rows.extend(
            prediction_metrics(models, feature_fn, test_windows, dict_name, (1, 5, 10, cfg.model_horizon))
        )
        for case_idx, (x0, theta0) in enumerate(initial_conditions):
            for model_name, model in models.items():
                all_rollouts[(dict_name, model_name, case_idx)] = run_closed_loop(
                    model, feature_fn, x0, theta0, cfg
                )

    closed_rows = closed_loop_metrics(all_rollouts, cfg)
    closed_summary = summarize_closed_loop(closed_rows)
    write_csv(BASELINE_RESULT_DIR / "prediction_metrics.csv", pred_rows)
    write_csv(BASELINE_RESULT_DIR / "closed_loop_metrics.csv", closed_rows)
    write_csv(BASELINE_RESULT_DIR / "closed_loop_summary.csv", closed_summary)
    plot_rollouts(all_rollouts, args.dictionaries, case_idx=0)
    write_report(cfg, pred_rows, closed_summary, model_meta)

    print(f"\nSaved results to {BASELINE_RESULT_DIR}")
    print(f"Saved figures to {BASELINE_FIG_DIR}")
    print(f"Finished in {(time.perf_counter() - start):.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
