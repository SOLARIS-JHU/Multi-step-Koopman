#!/usr/bin/env python3
"""Compare constant and phase-lifted D4-control EDMDc on the time-varying system.

This experiment keeps the online MPC problem as a box-constrained QP in the
scalar decision variables v_0, ..., v_{H-1}, but identifies a lifted control
map with known future phase features:

    [v_k,
     v_k sin(theta_k), v_k cos(theta_k),
     ...,
     v_k sin(4 theta_k), v_k cos(4 theta_k)].

The D4 dictionary/control set uses a Fourier-state closure with raw state,
phase Fourier features, state multiplied by Fourier features, and optional
phase-lifted controls.  A constant-control mode is included as a same-D4-state
baseline.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import os
from pathlib import Path
import time

import run_experiment as exp

os.environ.setdefault("MPLCONFIGDIR", str(exp.EXP_DIR / ".matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np


RESULT_DIR = exp.RESULT_DIR / "phase_lifted_controls"
FIG_DIR = exp.FIG_DIR / "phase_lifted_controls"
BASE_RESULT_DIR = RESULT_DIR
BASE_FIG_DIR = FIG_DIR
MAX_HARMONIC = 4
MODEL_NAMES = exp.MODEL_NAMES
CONTROL_MODES = ("constant-control", "phase-lifted-control")
DICTIONARY_NAME = "D4"
COS1_CONTROL_MODE = "cos1-control"
SIN1_CONTROL_MODE = "sin1-control"


@dataclass
class LiftedControlModel:
    e: np.ndarray
    f_lift: np.ndarray
    control_dim: int
    control_mode: str
    meta: dict


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def fourier_features(theta: np.ndarray, max_harmonic: int = MAX_HARMONIC) -> np.ndarray:
    theta = np.asarray(theta, dtype=float).reshape(-1)
    cols = []
    for h in range(1, max_harmonic + 1):
        cols.append(np.sin(h * theta))
        cols.append(np.cos(h * theta))
    return np.column_stack(cols)


def fourier_state_closure_features(x: np.ndarray, theta: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    phase = fourier_features(theta)
    state_phase = np.hstack([x[:, j : j + 1] * phase for j in range(exp.NX)])
    return np.hstack([np.ones((x.shape[0], 1)), x, phase, state_phase])


def control_harmonic_count(mode: str) -> int:
    if mode == "constant-control":
        return 0
    if mode == "phase-lifted-control":
        return MAX_HARMONIC
    prefix = "phase-lifted-control-h"
    if mode.startswith(prefix):
        count = int(mode[len(prefix) :])
        if count < 0 or count > MAX_HARMONIC:
            raise ValueError(f"control harmonic count must be in [0, {MAX_HARMONIC}]: {mode}")
        return count
    raise ValueError(f"unknown control mode: {mode}")


def control_feature_values(theta: np.ndarray, mode: str) -> np.ndarray:
    theta = np.asarray(theta, dtype=float).reshape(-1)
    if mode == COS1_CONTROL_MODE:
        return np.column_stack([np.ones(theta.size, dtype=float), np.cos(theta)])
    if mode == SIN1_CONTROL_MODE:
        return np.column_stack([np.ones(theta.size, dtype=float), np.sin(theta)])
    harmonic_count = control_harmonic_count(mode)
    if harmonic_count == 0:
        return np.ones((theta.size, 1), dtype=float)
    return np.hstack([np.ones((theta.size, 1), dtype=float), fourier_features(theta, harmonic_count)])


def lifted_control_windows(theta0: np.ndarray, v: np.ndarray, cfg: exp.Config, mode: str) -> np.ndarray:
    theta0 = np.asarray(theta0, dtype=float).reshape(-1)
    n_samples, horizon = v.shape
    blocks = []
    for k in range(horizon):
        theta_k = exp.wrap_angle(theta0 + exp.OMEGA * cfg.dt * k)
        gamma = control_feature_values(theta_k, mode)
        blocks.append(gamma * v[:, k : k + 1])
    return np.hstack(blocks)


def effective_f(model: LiftedControlModel, theta0: float, cfg: exp.Config) -> np.ndarray:
    f_eff = np.zeros((cfg.model_horizon * exp.NX, cfg.model_horizon), dtype=float)
    for k in range(cfg.model_horizon):
        theta_k = exp.wrap_angle(theta0 + exp.OMEGA * cfg.dt * k)
        gamma = control_feature_values(np.array([theta_k]), model.control_mode).reshape(-1)
        cols = slice(k * model.control_dim, (k + 1) * model.control_dim)
        f_eff[:, k] = model.f_lift[:, cols] @ gamma
    return f_eff


def decoder_matrix(p: int) -> np.ndarray:
    c = np.zeros((exp.NX, p), dtype=float)
    c[:, 1 : 1 + exp.NX] = np.eye(exp.NX)
    return c


def observable_indices(model: LiftedControlModel) -> np.ndarray | None:
    indices = model.meta.get("observable_indices")
    if indices is None:
        return None
    return np.asarray(indices, dtype=int)


def select_model_observables(model: LiftedControlModel, z: np.ndarray) -> np.ndarray:
    indices = observable_indices(model)
    if indices is None:
        return z
    return z[..., indices]


def fit_one_step(
    windows: exp.WindowData,
    cfg: exp.Config,
    mode: str,
) -> LiftedControlModel:
    z0 = fourier_state_closure_features(windows.x0, windows.theta0)
    theta1 = exp.wrap_angle(windows.theta0 + exp.OMEGA * cfg.dt)
    z1 = fourier_state_closure_features(windows.future[:, 0, :], theta1)
    u_lift = lifted_control_windows(windows.theta0, windows.v[:, :1], cfg, mode)
    phi = np.hstack([z0, u_lift])
    scale = 1.0 / phi.shape[0]
    theta_hat = exp.ridge_solve(scale * (phi.T @ phi), scale * (phi.T @ z1), cfg.ridge, (0,))
    p = z0.shape[1]
    cdim = u_lift.shape[1]
    a = theta_hat[:p, :].T
    b = theta_hat[p:, :].T
    cmat = decoder_matrix(p)
    e = np.zeros((cfg.model_horizon * exp.NX, p), dtype=float)
    f_lift = np.zeros((cfg.model_horizon * exp.NX, cfg.model_horizon * cdim), dtype=float)
    a_power = np.eye(p)
    for k in range(cfg.model_horizon):
        a_power = a @ a_power
        e[k * exp.NX : (k + 1) * exp.NX] = cmat @ a_power
        for j in range(k + 1):
            block = cmat @ np.linalg.matrix_power(a, k - j) @ b
            f_lift[k * exp.NX : (k + 1) * exp.NX, j * cdim : (j + 1) * cdim] = block
    return LiftedControlModel(
        e=e,
        f_lift=f_lift,
        control_dim=cdim,
        control_mode=mode,
        meta={"observable_dim": p, "control_dim": cdim},
    )


def multistep_normal_equations(
    windows: exp.WindowData,
    cfg: exp.Config,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    z0 = fourier_state_closure_features(windows.x0, windows.theta0)
    u_lift = lifted_control_windows(windows.theta0, windows.v[:, : cfg.model_horizon], cfg, mode)
    phi = np.hstack([z0, u_lift])
    targets = windows.future[:, : cfg.model_horizon, :].reshape(windows.future.shape[0], -1)
    scale = 1.0 / phi.shape[0]
    return scale * (phi.T @ phi), scale * (phi.T @ targets), z0.shape[1], u_lift.shape[1] // cfg.model_horizon


def fit_multistep_ridge(
    windows: exp.WindowData,
    cfg: exp.Config,
    mode: str,
) -> LiftedControlModel:
    gram, rhs, p, cdim = multistep_normal_equations(windows, cfg, mode)
    e = np.zeros((cfg.model_horizon * exp.NX, p), dtype=float)
    f_lift = np.zeros((cfg.model_horizon * exp.NX, cfg.model_horizon * cdim), dtype=float)
    for k in range(cfg.model_horizon):
        control_cols = p + np.arange((k + 1) * cdim)
        cols = np.r_[np.arange(p), control_cols]
        target_cols = slice(k * exp.NX, (k + 1) * exp.NX)
        theta = exp.ridge_solve(gram[np.ix_(cols, cols)], rhs[cols, target_cols], cfg.ridge, (0,))
        e[k * exp.NX : (k + 1) * exp.NX] = theta[:p, :].T
        f_lift[k * exp.NX : (k + 1) * exp.NX, : (k + 1) * cdim] = theta[p:, :].T
    return LiftedControlModel(
        e=e,
        f_lift=f_lift,
        control_dim=cdim,
        control_mode=mode,
        meta={"observable_dim": p, "control_dim": cdim},
    )


def fit_multistep_elastic_net(
    windows: exp.WindowData,
    cfg: exp.Config,
    mode: str,
) -> LiftedControlModel:
    gram, rhs, p, cdim = multistep_normal_equations(windows, cfg, mode)
    e = np.zeros((cfg.model_horizon * exp.NX, p), dtype=float)
    f_lift = np.zeros((cfg.model_horizon * exp.NX, cfg.model_horizon * cdim), dtype=float)
    iterations = []
    for k in range(cfg.model_horizon):
        control_cols = p + np.arange((k + 1) * cdim)
        cols = np.r_[np.arange(p), control_cols]
        target_cols = slice(k * exp.NX, (k + 1) * exp.NX)
        l1_weights = np.zeros(cols.size, dtype=float)
        l1_weights[:p] = 1.0
        l1_weights[: 1 + exp.NX] = 0.0
        theta, info = exp.elastic_net_solve(
            gram[np.ix_(cols, cols)],
            rhs[cols, target_cols],
            cfg.elastic_beta,
            cfg.elastic_tau,
            cfg.elastic_max_iter,
            cfg.elastic_tol,
            l1_weights,
            (0,),
        )
        iterations.append(info["iterations"])
        e[k * exp.NX : (k + 1) * exp.NX] = theta[:p, :].T
        f_lift[k * exp.NX : (k + 1) * exp.NX, : (k + 1) * cdim] = theta[p:, :].T
    active = np.max(np.abs(e), axis=0) > 1e-8
    return LiftedControlModel(
        e=e,
        f_lift=f_lift,
        control_dim=cdim,
        control_mode=mode,
        meta={
            "observable_dim": p,
            "control_dim": cdim,
            "active_observables": int(np.count_nonzero(active)),
            "iterations_mean": float(np.mean(iterations)),
            "iterations_max": int(np.max(iterations)),
        },
    )


def predict(model: LiftedControlModel, x0: np.ndarray, theta0: np.ndarray, v_plan: np.ndarray, cfg: exp.Config) -> np.ndarray:
    z = select_model_observables(model, fourier_state_closure_features(x0, theta0))
    u_lift = lifted_control_windows(theta0, v_plan, cfg, model.control_mode)
    flat = z @ model.e.T + u_lift @ model.f_lift.T
    return flat.reshape(x0.shape[0], cfg.model_horizon, exp.NX)


def build_qp(model: LiftedControlModel, theta0: float, cfg: exp.Config) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    f_eff = effective_f(model, theta0, cfg)
    weights = np.tile(np.array([1.0, 0.04, 0.02, 0.0], dtype=float), cfg.model_horizon)
    fw = f_eff * weights[:, None]
    gmat = f_eff.T @ fw + cfg.v_penalty * np.eye(cfg.model_horizon)
    if cfg.move_penalty > 0.0:
        dmat = exp.difference_penalty_matrix(cfg.model_horizon)
        gmat += cfg.move_penalty * (dmat.T @ dmat)
    gmat = 0.5 * (gmat + gmat.T)
    lipschitz = 2.0 * max(float(np.linalg.eigvalsh(gmat).max()), 1e-12)
    return f_eff, gmat, 1.0 / lipschitz, weights


def run_closed_loop(model: LiftedControlModel, x0: np.ndarray, theta0: float, cfg: exp.Config) -> dict[str, np.ndarray]:
    x = x0.copy()
    theta = float(theta0)
    states = np.zeros((cfg.mpc_steps + 1, exp.NX), dtype=float)
    phases = np.zeros(cfg.mpc_steps + 1, dtype=float)
    controls = np.zeros(cfg.mpc_steps, dtype=float)
    states[0] = x
    phases[0] = theta
    target = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=float), cfg.model_horizon)
    warm = None
    for k in range(cfg.mpc_steps):
        z = select_model_observables(
            model,
            fourier_state_closure_features(x.reshape(1, -1), np.array([theta])).reshape(-1),
        )
        f_eff, gmat, qstep, weights = build_qp(model, theta, cfg)
        offset = model.e @ z - target
        hvec = f_eff.T @ (weights * offset)
        v_plan = exp.solve_box_qp(gmat, hvec, qstep, cfg.v_bound, warm)
        controls[k] = float(v_plan[0])
        warm = exp.shifted_warm(v_plan)
        x, theta = exp.rk4_step(x, theta, controls[k], cfg.dt)
        states[k + 1] = x
        phases[k + 1] = theta
    return {
        "time": np.arange(cfg.mpc_steps + 1) * cfg.dt,
        "states": states,
        "theta": phases,
        "v": controls,
    }


def closed_loop_metrics(rows_keyed: dict[tuple[str, str, int], dict[str, np.ndarray]], cfg: exp.Config) -> list[dict]:
    rows = []
    for (mode, model_name, case_idx), rollout in rows_keyed.items():
        states = rollout["states"]
        v = rollout["v"]
        y_err = states[:, 0] - 1.0
        rows.append(
            {
                "dictionary": DICTIONARY_NAME,
                "control_mode": mode,
                "model": model_name,
                "case": case_idx,
                "rms_y_error": float(np.sqrt(np.mean(y_err**2))),
                "mean_abs_y_error": float(np.mean(np.abs(y_err))),
                "final_abs_y_error": float(abs(y_err[-1])),
                "mean_abs_v": float(np.mean(np.abs(v))),
                "max_abs_v": float(np.max(np.abs(v))),
                "mean_abs_u": float(np.mean(np.abs(states[:, 3]))),
            }
        )
    return rows


def summarize_closed_loop(rows: list[dict]) -> list[dict]:
    out = []
    keys = sorted({(row["control_mode"], row["model"]) for row in rows})
    for mode, model_name in keys:
        subset = [row for row in rows if row["control_mode"] == mode and row["model"] == model_name]
        out.append(
            {
                "dictionary": DICTIONARY_NAME,
                "control_mode": mode,
                "model": model_name,
                "cases": len(subset),
                "mean_rms_y_error": float(np.mean([row["rms_y_error"] for row in subset])),
                "median_rms_y_error": float(np.median([row["rms_y_error"] for row in subset])),
                "mean_final_abs_y_error": float(np.mean([row["final_abs_y_error"] for row in subset])),
                "mean_abs_v": float(np.mean([row["mean_abs_v"] for row in subset])),
                "max_abs_v": float(np.max([row["max_abs_v"] for row in subset])),
                "mean_abs_u": float(np.mean([row["mean_abs_u"] for row in subset])),
            }
        )
    return out


def prediction_metrics(models: dict[tuple[str, str], LiftedControlModel], windows: exp.WindowData, cfg: exp.Config) -> list[dict]:
    rows = []
    horizons = tuple(h for h in (1, 5, 10, cfg.model_horizon) if h <= cfg.model_horizon)
    for (mode, model_name), model in models.items():
        pred = predict(model, windows.x0, windows.theta0, windows.v[:, : cfg.model_horizon], cfg)
        err = pred - windows.future[:, : cfg.model_horizon, :]
        for horizon in horizons:
            h = horizon - 1
            rows.append(
                {
                    "dictionary": DICTIONARY_NAME,
                    "control_mode": mode,
                    "model": model_name,
                    "horizon": horizon,
                    "state_rmse": float(np.sqrt(np.mean(err[:, h, :] ** 2))),
                    "y_rmse": float(np.sqrt(np.mean(err[:, h, 0] ** 2))),
                    "u_rmse": float(np.sqrt(np.mean(err[:, h, 3] ** 2))),
                }
            )
    return rows


def true_plan_rollout(x0: np.ndarray, theta0: float, v_plan: np.ndarray, cfg: exp.Config) -> np.ndarray:
    x = x0.copy()
    theta = float(theta0)
    states = np.zeros((cfg.model_horizon, exp.NX), dtype=float)
    for k, v in enumerate(v_plan):
        x, theta = exp.rk4_step(x, theta, float(v), cfg.dt)
        states[k] = x
    return states


def plan_cost(states: np.ndarray, v_plan: np.ndarray, cfg: exp.Config) -> float:
    target = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=float), cfg.model_horizon)
    weights = np.tile(np.array([1.0, 0.04, 0.02, 0.0], dtype=float), cfg.model_horizon)
    flat = states.reshape(-1)
    value = float(np.sum(weights * (flat - target) ** 2) + cfg.v_penalty * np.sum(v_plan**2))
    if cfg.move_penalty > 0.0 and len(v_plan) > 1:
        value += cfg.move_penalty * float(np.sum(np.diff(v_plan) ** 2))
    return value


def plan_diagnostics(
    models: dict[tuple[str, str], LiftedControlModel],
    initial_conditions: list[tuple[np.ndarray, float]],
    cfg: exp.Config,
) -> tuple[list[dict], list[dict], list[dict]]:
    horizon_acc: dict[tuple[str, str, int], dict] = {}
    objective_acc: dict[tuple[str, str], dict] = {}
    sensitivity_acc: dict[tuple[str, str], dict] = {}
    target = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=float), cfg.model_horizon)
    eps = 1e-4
    for key, model in models.items():
        mode, model_name = key
        objective_acc[key] = {
            "count": 0,
            "sum_pred_cost": 0.0,
            "sum_true_cost": 0.0,
            "sum_abs_v": 0.0,
            "sum_frac_outside_train_amp": 0.0,
            "sum_frac_near_bound": 0.0,
            "max_abs_v": 0.0,
        }
        sensitivity_acc[key] = {
            "count": 0,
            "sum_learned": 0.0,
            "sum_true": 0.0,
            "sum_sq_error": 0.0,
        }
        for x0, theta0 in initial_conditions:
            x = x0.copy()
            theta = float(theta0)
            warm = None
            for _ in range(cfg.mpc_steps):
                z = select_model_observables(
                    model,
                    fourier_state_closure_features(x.reshape(1, -1), np.array([theta])).reshape(-1),
                )
                f_eff, gmat, qstep, weights = build_qp(model, theta, cfg)
                hvec = f_eff.T @ (weights * (model.e @ z - target))
                v_plan = exp.solve_box_qp(gmat, hvec, qstep, cfg.v_bound, warm)
                pred_flat = model.e @ z + f_eff @ v_plan
                pred = pred_flat.reshape(cfg.model_horizon, exp.NX)
                true = true_plan_rollout(x, theta, v_plan, cfg)
                err = pred - true
                obj = objective_acc[key]
                obj["count"] += 1
                obj["sum_pred_cost"] += plan_cost(pred, v_plan, cfg)
                obj["sum_true_cost"] += plan_cost(true, v_plan, cfg)
                obj["sum_abs_v"] += float(np.mean(np.abs(v_plan)))
                obj["sum_frac_outside_train_amp"] += float(np.mean(np.abs(v_plan) > cfg.v_train_amp))
                obj["sum_frac_near_bound"] += float(np.mean(np.abs(v_plan) > 0.98 * cfg.v_bound))
                obj["max_abs_v"] = max(obj["max_abs_v"], float(np.max(np.abs(v_plan))))
                v_perturbed = v_plan.copy()
                v_perturbed[0] += eps
                true_perturbed = true_plan_rollout(x, theta, v_perturbed, cfg)
                true_sens = float((true_perturbed[-1, 0] - true[-1, 0]) / eps)
                learned_sens = float(f_eff[(cfg.model_horizon - 1) * exp.NX, 0])
                sens = sensitivity_acc[key]
                sens["count"] += 1
                sens["sum_learned"] += learned_sens
                sens["sum_true"] += true_sens
                sens["sum_sq_error"] += (learned_sens - true_sens) ** 2
                for h in range(cfg.model_horizon):
                    hkey = (mode, model_name, h + 1)
                    if hkey not in horizon_acc:
                        horizon_acc[hkey] = {
                            "count": 0,
                            "sum_y_sq": 0.0,
                            "sum_state_sq": 0.0,
                            "sum_pred_target": 0.0,
                            "sum_true_target": 0.0,
                        }
                    acc = horizon_acc[hkey]
                    acc["count"] += 1
                    acc["sum_y_sq"] += float(err[h, 0] ** 2)
                    acc["sum_state_sq"] += float(np.sum(err[h] ** 2))
                    acc["sum_pred_target"] += float(abs(pred[h, 0] - 1.0))
                    acc["sum_true_target"] += float(abs(true[h, 0] - 1.0))
                x, theta = exp.rk4_step(x, theta, float(v_plan[0]), cfg.dt)
                warm = exp.shifted_warm(v_plan)

    horizon_rows = []
    for (mode, model_name, horizon), acc in sorted(horizon_acc.items()):
        count = acc["count"]
        pred_target = acc["sum_pred_target"] / count
        true_target = acc["sum_true_target"] / count
        horizon_rows.append(
            {
                "dictionary": DICTIONARY_NAME,
                "control_mode": mode,
                "model": model_name,
                "horizon": horizon,
                "samples": count,
                "state_rmse": float(np.sqrt(acc["sum_state_sq"] / (count * exp.NX))),
                "y_rmse": float(np.sqrt(acc["sum_y_sq"] / count)),
                "pred_target_mae": pred_target,
                "true_target_mae": true_target,
                "target_optimism_gap": true_target - pred_target,
            }
        )
    objective_rows = []
    for (mode, model_name), obj in sorted(objective_acc.items()):
        count = obj["count"]
        objective_rows.append(
            {
                "dictionary": DICTIONARY_NAME,
                "control_mode": mode,
                "model": model_name,
                "plans": count,
                "mean_predicted_plan_cost": obj["sum_pred_cost"] / count,
                "mean_true_plan_cost": obj["sum_true_cost"] / count,
                "mean_true_minus_predicted_cost": (obj["sum_true_cost"] - obj["sum_pred_cost"]) / count,
                "mean_abs_v_plan": obj["sum_abs_v"] / count,
                "mean_fraction_plan_v_outside_train_amp": obj["sum_frac_outside_train_amp"] / count,
                "mean_fraction_plan_v_near_bound": obj["sum_frac_near_bound"] / count,
                "max_abs_v_plan": obj["max_abs_v"],
            }
        )
    sensitivity_rows = []
    for (mode, model_name), sens in sorted(sensitivity_acc.items()):
        count = sens["count"]
        sensitivity_rows.append(
            {
                "dictionary": DICTIONARY_NAME,
                "control_mode": mode,
                "model": model_name,
                "samples": count,
                "mean_learned_terminal_y_sensitivity_to_v0": sens["sum_learned"] / count,
                "mean_true_terminal_y_sensitivity_to_v0": sens["sum_true"] / count,
                "sensitivity_rmse": float(np.sqrt(sens["sum_sq_error"] / count)),
            }
        )
    return horizon_rows, objective_rows, sensitivity_rows


def plot_rollouts(all_rollouts: dict[tuple[str, str, int], dict[str, np.ndarray]]) -> None:
    colors = {
        "one-step": "#3366aa",
        "multi-step ridge": "#bb4433",
        "multi-step elastic-net": "#228855",
    }
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for mode in CONTROL_MODES:
        fig, axes = plt.subplots(3, 1, figsize=(8.0, 7.4), dpi=180, sharex=True)
        for model_name in MODEL_NAMES:
            rollout = all_rollouts[(mode, model_name, 0)]
            time = rollout["time"]
            states = rollout["states"]
            v = rollout["v"]
            axes[0].plot(time, states[:, 0], lw=2.0, color=colors[model_name], label=model_name)
            axes[1].plot(time, states[:, 3], lw=2.0, color=colors[model_name])
            axes[2].plot(time[:-1], np.abs(v), lw=2.0, color=colors[model_name])
        axes[0].axhline(1.0, color="0.2", lw=1.0, ls="--")
        axes[0].set_title(f"{DICTIONARY_NAME} {mode}: controlled trajectory, R=1e-3")
        axes[0].set_ylabel("y")
        axes[1].set_ylabel("u")
        axes[2].set_ylabel("|v|")
        axes[2].set_xlabel("time")
        for ax in axes:
            ax.grid(True, alpha=0.3)
        axes[0].legend(frameon=False, ncols=3, fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"{mode}_controlled_trajectory_case0.png", bbox_inches="tight")
        plt.close(fig)


def plot_horizon(rows: list[dict], metric: str, out_name: str, ylabel: str) -> None:
    colors = {
        "one-step": "#3366aa",
        "multi-step ridge": "#bb4433",
        "multi-step elastic-net": "#228855",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), dpi=180, sharey=True)
    for ax, mode in zip(axes, CONTROL_MODES):
        for model_name in MODEL_NAMES:
            subset = [row for row in rows if row["control_mode"] == mode and row["model"] == model_name]
            subset = sorted(subset, key=lambda row: row["horizon"])
            ax.plot(
                [row["horizon"] for row in subset],
                [row[metric] for row in subset],
                lw=2.0,
                color=colors[model_name],
                label=model_name,
            )
        ax.axhline(0.0, color="0.2", lw=0.8)
        ax.set_title(f"{DICTIONARY_NAME} {mode}")
        ax.set_xlabel("prediction horizon")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / out_name, bbox_inches="tight")
    plt.close(fig)


def write_report(
    cfg: exp.Config,
    pred_rows: list[dict],
    closed_summary: list[dict],
    horizon_rows: list[dict],
    objective_rows: list[dict],
    sensitivity_rows: list[dict],
    model_meta: dict[tuple[str, str], dict],
) -> None:
    lines = [
        "# D4 Phase-Lifted Control Experiment",
        "",
        f"- Dictionary/control set: `{DICTIONARY_NAME}`",
        f"- State dictionary: Fourier-state closure up to harmonic {MAX_HARMONIC}",
        f"- Control penalty `R`: {cfg.v_penalty:g}",
        f"- MPC/model horizon: {cfg.model_horizon}",
        f"- Closed-loop steps/cases: {cfg.mpc_steps} / {cfg.closed_loop_cases}",
        "",
        "## Model Dimensions",
        "",
        "| dictionary | control mode | model | observables | control channels per step | active observables |",
        "|---|---|---|---:|---:|---:|",
    ]
    for (mode, model_name), meta in sorted(model_meta.items()):
        lines.append(
            f"| {DICTIONARY_NAME} | {mode} | {model_name} | {meta.get('observable_dim')} | "
            f"{meta.get('control_dim')} | {meta.get('active_observables', '')} |"
        )
    lines.extend(
        [
            "",
            f"## Held-Out Open-Loop Prediction at Horizon {cfg.model_horizon}",
            "",
            "| dictionary | control mode | model | state RMSE | y RMSE | u RMSE |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for row in pred_rows:
        if row["horizon"] == cfg.model_horizon:
            lines.append(
                f"| {DICTIONARY_NAME} | {row['control_mode']} | {row['model']} | {row['state_rmse']:.6g} | "
                f"{row['y_rmse']:.6g} | {row['u_rmse']:.6g} |"
            )
    lines.extend(
        [
            "",
            "## Closed-Loop Summary",
            "",
            "| dictionary | control mode | model | mean RMS y error | final | mean abs v | max abs v |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in closed_summary:
        lines.append(
            f"| {DICTIONARY_NAME} | {row['control_mode']} | {row['model']} | {row['mean_rms_y_error']:.6g} | "
            f"{row['mean_final_abs_y_error']:.6g} | {row['mean_abs_v']:.6g} | "
            f"{row['max_abs_v']:.6g} |"
        )
    lines.extend(
        [
            "",
            f"## Plan-Conditioned Prediction at Horizon {cfg.model_horizon}",
            "",
            "| dictionary | control mode | model | y RMSE | optimism gap | predicted target MAE | true target MAE |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in horizon_rows:
        if row["horizon"] == cfg.model_horizon:
            lines.append(
                f"| {DICTIONARY_NAME} | {row['control_mode']} | {row['model']} | {row['y_rmse']:.6g} | "
                f"{row['target_optimism_gap']:.6g} | {row['pred_target_mae']:.6g} | "
                f"{row['true_target_mae']:.6g} |"
            )
    lines.extend(
        [
            "",
            "## Planned Control Distribution",
            "",
            "| dictionary | control mode | model | mean abs v plan | max abs v plan | frac outside train amp | frac near bound | cost gap |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in objective_rows:
        lines.append(
            f"| {DICTIONARY_NAME} | {row['control_mode']} | {row['model']} | {row['mean_abs_v_plan']:.6g} | "
            f"{row['max_abs_v_plan']:.6g} | {row['mean_fraction_plan_v_outside_train_amp']:.6g} | "
            f"{row['mean_fraction_plan_v_near_bound']:.6g} | {row['mean_true_minus_predicted_cost']:.6g} |"
        )
    lines.extend(
        [
            "",
            "## Terminal y Sensitivity to First v",
            "",
            "| dictionary | control mode | model | learned mean | true mean | sensitivity RMSE |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for row in sensitivity_rows:
        lines.append(
            f"| {DICTIONARY_NAME} | {row['control_mode']} | {row['model']} | "
            f"{row['mean_learned_terminal_y_sensitivity_to_v0']:.6g} | "
            f"{row['mean_true_terminal_y_sensitivity_to_v0']:.6g} | "
            f"{row['sensitivity_rmse']:.6g} |"
        )
    lines.extend(
        [
            "",
            "Figures are in `figures/phase_lifted_controls/`.",
        ]
    )
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / "report.md").write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-trajectories", type=int, default=exp.Config.train_trajectories)
    parser.add_argument("--test-trajectories", type=int, default=exp.Config.test_trajectories)
    parser.add_argument("--trajectory-steps", type=int, default=exp.Config.trajectory_steps)
    parser.add_argument("--horizon", type=int, default=exp.Config.model_horizon)
    parser.add_argument("--mpc-steps", type=int, default=exp.Config.mpc_steps)
    parser.add_argument("--closed-loop-cases", type=int, default=exp.Config.closed_loop_cases)
    parser.add_argument("--v-penalty", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=exp.Config.seed)
    parser.add_argument(
        "--output-tag",
        type=str,
        default=None,
        help="Optional subdirectory name under the D4 result/figure folders.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    global RESULT_DIR, FIG_DIR
    if args.output_tag:
        RESULT_DIR = BASE_RESULT_DIR / args.output_tag
        FIG_DIR = BASE_FIG_DIR / args.output_tag
    cfg = exp.Config(
        train_trajectories=args.train_trajectories,
        test_trajectories=args.test_trajectories,
        trajectory_steps=args.trajectory_steps,
        model_horizon=args.horizon,
        mpc_steps=args.mpc_steps,
        closed_loop_cases=args.closed_loop_cases,
        v_penalty=args.v_penalty,
        seed=args.seed,
    )
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rng = np.random.default_rng(cfg.seed)
    print("Generating datasets...")
    train = exp.generate_dataset(rng, cfg.train_trajectories, cfg.trajectory_steps, cfg.dt, cfg.v_train_amp)
    test = exp.generate_dataset(rng, cfg.test_trajectories, cfg.trajectory_steps, cfg.dt, cfg.v_train_amp)
    train_windows = exp.make_windows(train, cfg.model_horizon)
    test_windows = exp.make_windows(test, cfg.model_horizon)
    print(f"Training windows: {train_windows.x0.shape[0]}, test windows: {test_windows.x0.shape[0]}")

    models: dict[tuple[str, str], LiftedControlModel] = {}
    model_meta: dict[tuple[str, str], dict] = {}
    for mode in CONTROL_MODES:
        print(f"\nFitting {mode} models...")
        models[(mode, "one-step")] = fit_one_step(train_windows, cfg, mode)
        models[(mode, "multi-step ridge")] = fit_multistep_ridge(train_windows, cfg, mode)
        models[(mode, "multi-step elastic-net")] = fit_multistep_elastic_net(train_windows, cfg, mode)
        for model_name in MODEL_NAMES:
            model_meta[(mode, model_name)] = models[(mode, model_name)].meta

    pred_rows = prediction_metrics(models, test_windows, cfg)
    initial_conditions = exp.closed_loop_initial_conditions(cfg)
    all_rollouts: dict[tuple[str, str, int], dict[str, np.ndarray]] = {}
    for mode in CONTROL_MODES:
        for model_name in MODEL_NAMES:
            model = models[(mode, model_name)]
            for case_idx, (x0, theta0) in enumerate(initial_conditions):
                all_rollouts[(mode, model_name, case_idx)] = run_closed_loop(model, x0, theta0, cfg)
            print(f"Closed loop done: {mode} / {model_name}")

    closed_rows = closed_loop_metrics(all_rollouts, cfg)
    closed_summary = summarize_closed_loop(closed_rows)
    horizon_rows, objective_rows, sensitivity_rows = plan_diagnostics(models, initial_conditions, cfg)

    write_csv(RESULT_DIR / "prediction_metrics.csv", pred_rows)
    write_csv(RESULT_DIR / "closed_loop_metrics.csv", closed_rows)
    write_csv(RESULT_DIR / "closed_loop_summary.csv", closed_summary)
    write_csv(RESULT_DIR / "plan_conditioned_horizon_summary.csv", horizon_rows)
    write_csv(RESULT_DIR / "plan_objective_summary.csv", objective_rows)
    write_csv(RESULT_DIR / "control_sensitivity_summary.csv", sensitivity_rows)
    plot_rollouts(all_rollouts)
    plot_horizon(horizon_rows, "y_rmse", "plan_conditioned_y_rmse_by_horizon.png", "plan-conditioned y RMSE")
    plot_horizon(
        horizon_rows,
        "target_optimism_gap",
        "plan_conditioned_optimism_by_horizon.png",
        "true target MAE - predicted target MAE",
    )
    write_report(cfg, pred_rows, closed_summary, horizon_rows, objective_rows, sensitivity_rows, model_meta)
    print(f"Saved results to {RESULT_DIR}")
    print(f"Saved figures to {FIG_DIR}")
    print(f"Finished in {time.perf_counter() - start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
