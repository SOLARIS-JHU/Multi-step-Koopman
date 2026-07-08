#!/usr/bin/env python3
"""Paper-style D4/H1 model comparison with configurable RLS and pruning.

This script keeps the D4/H1 data generation, dictionary, MPC horizon, loss, and
constraints used by ``run_d4_h1_ridge_sweep.py``.  It adds two paper-facing
baselines at a representative regularization setting:

* a fixed-dictionary relaxed shifted-refit RLS model, optionally with ridge;
* a pruned direct multi-step model, fit either by ridge or elastic-net and
  selected so pruning does not materially degrade held-out H-step prediction.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time

import numpy as np

import d4_h1_common as six
import run_experiment as exp
import run_phase_lifted_control_experiment as d4

os.environ.setdefault("MPLCONFIGDIR", str(exp.EXP_DIR / ".matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt


CONTROL_MODE = "phase-lifted-control-h1"
BASE_RESULT_DIR = exp.RESULT_DIR / "d4_h1_ridge_sweep"
BASE_FIG_DIR = exp.FIG_DIR / "d4_h1_ridge_sweep"
MODEL_NAMES = ("one-step", "RLS", "multi-step", "pruned multi-step")
MODEL_COLORS = {
    "one-step": "#d62728",
    "RLS": "#ff7f0e",
    "multi-step": "#08519c",
    "pruned multi-step": "#74c476",
}
MODEL_LINESTYLES = {
    "one-step": "-",
    "RLS": "-.",
    "multi-step": "--",
    "pruned multi-step": ":",
}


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


def parse_float_values(text: str) -> list[float]:
    return [float(item) for item in text.split(",") if item.strip()]


def unregularized_lstsq_from_gram(gram: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    return np.linalg.pinv(gram, rcond=1e-10) @ rhs


def true_observable_horizon(windows: exp.WindowData, cfg: exp.Config) -> np.ndarray:
    rows = []
    for h in range(cfg.model_horizon):
        theta_h = exp.wrap_angle(windows.theta0 + exp.OMEGA * cfg.dt * (h + 1))
        rows.append(d4.fourier_state_closure_features(windows.future[:, h, :], theta_h))
    return np.stack(rows, axis=1)


def one_step_model_from_row_matrices(
    a_row: np.ndarray,
    b_row: np.ndarray,
    cfg: exp.Config,
    mode: str,
    meta: dict,
) -> d4.LiftedControlModel:
    p = a_row.shape[0]
    cdim = b_row.shape[0]
    cmat = d4.decoder_matrix(p)
    a_col = a_row.T
    b_col = b_row.T
    e = np.zeros((cfg.model_horizon * exp.NX, p), dtype=float)
    f_lift = np.zeros((cfg.model_horizon * exp.NX, cfg.model_horizon * cdim), dtype=float)
    a_power = np.eye(p)
    for k in range(cfg.model_horizon):
        a_power = a_col @ a_power
        e[k * exp.NX : (k + 1) * exp.NX] = cmat @ a_power
        for j in range(k + 1):
            block = cmat @ np.linalg.matrix_power(a_col, k - j) @ b_col
            f_lift[k * exp.NX : (k + 1) * exp.NX, j * cdim : (j + 1) * cdim] = block
    return d4.LiftedControlModel(e=e, f_lift=f_lift, control_dim=cdim, control_mode=mode, meta=meta)


def paper_rls_normal_equations_from_rollout(
    z0: np.ndarray,
    u_horizon: np.ndarray,
    true_z: np.ndarray,
    a_row: np.ndarray,
    b_row: np.ndarray,
    cfg: exp.Config,
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate shifted RLS refit statistics from the current rollout.

    Shapes use N_win = number of training windows, p = observable dimension,
    and cdim = lifted control dimension:
        z0: (N_win, p)
        u_horizon: (N_win, H, cdim)
        true_z: (N_win, H, p)
        a_row: (p, p), b_row: (cdim, p)
        gram: (p + cdim, p + cdim), rhs: (p + cdim, p)
    """
    p = a_row.shape[0]
    cdim = b_row.shape[0]
    gram = np.zeros((p + cdim, p + cdim), dtype=float)
    rhs = np.zeros((p + cdim, p), dtype=float)
    zhat = z0.copy()
    for h in range(cfg.model_horizon - 1):
        u_shift = u_horizon[:, h + 1, :]
        target = true_z[:, h + 1, :]
        gram[:p, :p] += zhat.T @ zhat
        gram[:p, p:] += zhat.T @ u_shift
        gram[p:, :p] += u_shift.T @ zhat
        gram[p:, p:] += u_shift.T @ u_shift
        rhs[:p, :] += zhat.T @ target
        rhs[p:, :] += u_shift.T @ target
        zhat = zhat @ a_row + u_horizon[:, h, :] @ b_row

    scale = 1.0 / (z0.shape[0] * (cfg.model_horizon - 1))
    return scale * gram, scale * rhs


def fit_rls_model(
    windows: exp.WindowData,
    cfg: exp.Config,
    mode: str,
    gamma: float,
    max_iter: int,
    rel_fixed_tol: float,
    ridge_beta: float = 0.0,
) -> d4.LiftedControlModel:
    z0 = d4.fourier_state_closure_features(windows.x0, windows.theta0)
    true_z = true_observable_horizon(windows, cfg)
    u_full = d4.lifted_control_windows(windows.theta0, windows.v[:, : cfg.model_horizon], cfg, mode)
    u_horizon = u_full.reshape(windows.x0.shape[0], cfg.model_horizon, -1)
    p = z0.shape[1]
    cdim = u_horizon.shape[2]

    phi0 = np.hstack([z0, u_horizon[:, 0, :]])
    scale = 1.0 / phi0.shape[0]
    if ridge_beta > 0.0:
        theta = exp.ridge_solve(
            scale * (phi0.T @ phi0),
            scale * (phi0.T @ true_z[:, 0, :]),
            ridge_beta,
            (0,),
        )
    else:
        theta = unregularized_lstsq_from_gram(scale * (phi0.T @ phi0), scale * (phi0.T @ true_z[:, 0, :]))
    a_row = theta[:p, :]
    b_row = theta[p:, :]

    rel_fixed_history: list[float] = []
    rel_step_history: list[float] = []
    stop_reason = "max_iterations"
    iterations_run = 0
    for iteration in range(1, max_iter + 1):
        gram, rhs = paper_rls_normal_equations_from_rollout(z0, u_horizon, true_z, a_row, b_row, cfg)
        if ridge_beta > 0.0:
            theta_tilde = exp.ridge_solve(gram, rhs, ridge_beta, (0,))
        else:
            theta_tilde = unregularized_lstsq_from_gram(gram, rhs)
        a_tilde = theta_tilde[:p, :]
        b_tilde = theta_tilde[p:, :]

        denom = max(float(np.sqrt(np.linalg.norm(a_row) ** 2 + np.linalg.norm(b_row) ** 2)), 1e-12)
        rel_fixed = float(np.sqrt(np.linalg.norm(a_tilde - a_row) ** 2 + np.linalg.norm(b_tilde - b_row) ** 2) / denom)
        rel_step = float(gamma * rel_fixed)
        rel_fixed_history.append(rel_fixed)
        rel_step_history.append(rel_step)

        a_row = (1.0 - gamma) * a_row + gamma * a_tilde
        b_row = (1.0 - gamma) * b_row + gamma * b_tilde
        iterations_run = iteration
        if rel_fixed < rel_fixed_tol:
            stop_reason = f"rel_fixed_below_{rel_fixed_tol:g}"
            break

    meta = {
        "fit": "paper-style fixed-dictionary RLS baseline"
        + (" with ridge" if ridge_beta > 0.0 else ", no ridge"),
        "observable_dim": int(p),
        "control_dim": int(cdim),
        "rls_gamma": float(gamma),
        "rls_ridge_beta": float(ridge_beta),
        "rls_max_iter": int(max_iter),
        "rls_iterations_run": int(iterations_run),
        "rls_rel_fixed_tol": float(rel_fixed_tol),
        "rls_stop_reason": stop_reason,
        "rls_rel_fixed_final": rel_fixed_history[-1] if rel_fixed_history else None,
        "rls_rel_fixed_history": rel_fixed_history,
        "rls_rel_step_history": rel_step_history,
        "spectral_radius_A": float(max(abs(np.linalg.eigvals(a_row)))),
    }
    return one_step_model_from_row_matrices(a_row, b_row, cfg, mode, meta)


def prune_multistep_model(model: d4.LiftedControlModel, threshold: float) -> d4.LiftedControlModel:
    scores = np.linalg.norm(model.e, ord=np.inf, axis=0)
    keep = scores > threshold
    keep[: 1 + exp.NX] = True
    indices = np.flatnonzero(keep)
    meta = dict(model.meta)
    meta.update(
        {
            "full_observable_dim": int(model.e.shape[1]),
            "observable_dim": int(indices.size),
            "kept_observables": int(indices.size),
            "pruned_observables": int(model.e.shape[1] - indices.size),
            "prune_threshold": float(threshold),
            "observable_indices": indices.tolist(),
            "prune_rule": "keep raw state/bias and lifted observables with ||E[:,j]||_inf > threshold",
        }
    )
    return d4.LiftedControlModel(
        e=model.e[:, indices].copy(),
        f_lift=model.f_lift.copy(),
        control_dim=model.control_dim,
        control_mode=model.control_mode,
        meta=meta,
    )


def final_y_rmse(model: d4.LiftedControlModel, windows: exp.WindowData, cfg: exp.Config) -> float:
    pred = d4.predict(model, windows.x0, windows.theta0, windows.v[:, : cfg.model_horizon], cfg)
    err = pred[:, -1, 0] - windows.future[:, cfg.model_horizon - 1, 0]
    return float(np.sqrt(np.mean(err**2)))


def select_pruned_model(
    base_model: d4.LiftedControlModel,
    windows: exp.WindowData,
    cfg: exp.Config,
    thresholds: list[float],
    max_relative_increase: float,
    max_absolute_increase: float,
) -> tuple[d4.LiftedControlModel, list[dict]]:
    base_rmse = final_y_rmse(base_model, windows, cfg)
    rows = []
    candidates = []
    for threshold in sorted(set(thresholds)):
        pruned = prune_multistep_model(base_model, threshold)
        rmse = final_y_rmse(pruned, windows, cfg)
        pruned_count = pruned.meta["pruned_observables"]
        rel_increase = (rmse - base_rmse) / max(base_rmse, 1e-12)
        abs_increase = rmse - base_rmse
        acceptable = pruned_count > 0 and rel_increase <= max_relative_increase and abs_increase <= max_absolute_increase
        row = {
            "threshold": threshold,
            "base_horizon_y_rmse": base_rmse,
            "pruned_horizon_y_rmse": rmse,
            "absolute_increase": abs_increase,
            "relative_increase": rel_increase,
            "kept_observables": pruned.meta["kept_observables"],
            "pruned_observables": pruned_count,
            "acceptable": int(acceptable),
        }
        rows.append(row)
        if acceptable:
            candidates.append((pruned_count, threshold, pruned))
    if not candidates:
        raise RuntimeError(
            "No pruning threshold removed observables while staying within the requested open-loop error tolerance. "
            "Try a looser tolerance or a denser threshold grid."
        )
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2], rows


def prediction_rows(models: dict[str, d4.LiftedControlModel], windows: exp.WindowData, cfg: exp.Config) -> list[dict]:
    rows = []
    horizons = tuple(h for h in (1, 5, 10, 20, cfg.model_horizon) if h <= cfg.model_horizon)
    for model_name, model in models.items():
        pred = d4.predict(model, windows.x0, windows.theta0, windows.v[:, : cfg.model_horizon], cfg)
        err = pred - windows.future[:, : cfg.model_horizon, :]
        for horizon in horizons:
            hidx = horizon - 1
            rows.append(
                {
                    "model": model_name,
                    "horizon": horizon,
                    "state_rmse": float(np.sqrt(np.mean(err[:, hidx, :] ** 2))),
                    "y_rmse": float(np.sqrt(np.mean(err[:, hidx, 0] ** 2))),
                    "u_rmse": float(np.sqrt(np.mean(err[:, hidx, 3] ** 2))),
                }
            )
    return rows


def summarize_open_loop(pred_rows: list[dict], horizon: int) -> list[dict]:
    return [
        {
            "model": row["model"],
            "horizon": row["horizon"],
            "state_rmse": row["state_rmse"],
            "y_rmse": row["y_rmse"],
            "u_rmse": row["u_rmse"],
        }
        for row in pred_rows
        if row["horizon"] == horizon
    ]


def summarize_closed_loop(metrics: list[dict]) -> list[dict]:
    rows = []
    for model_name in MODEL_NAMES:
        subset = [row for row in metrics if row["model"] == model_name]
        rows.append(
            {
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
    return rows


def model_metadata_rows(models: dict[str, d4.LiftedControlModel], cfg: exp.Config, ridge: float) -> list[dict]:
    rows = []
    for model_name, model in models.items():
        meta = dict(model.meta)
        rows.append(
            {
                "model": model_name,
                "ridge": meta.get("l2_beta", ridge if model_name == "one-step" else ""),
                "horizon": cfg.model_horizon,
                "observable_dim": meta.get("observable_dim"),
                "full_observable_dim": meta.get("full_observable_dim", meta.get("observable_dim")),
                "kept_observables": meta.get("kept_observables", meta.get("observable_dim")),
                "pruned_observables": meta.get("pruned_observables", 0),
                "control_dim": meta.get("control_dim"),
                "fit_type": meta.get("fit_type", ""),
                "l2_beta": meta.get("l2_beta", ""),
                "l1_tau": meta.get("l1_tau", ""),
                "prune_threshold": meta.get("prune_threshold", ""),
                "rls_gamma": meta.get("rls_gamma", ""),
                "rls_ridge_beta": meta.get("rls_ridge_beta", ""),
                "rls_iterations_run": meta.get("rls_iterations_run", ""),
                "rls_rel_fixed_final": meta.get("rls_rel_fixed_final", ""),
                "spectral_radius_A": meta.get("spectral_radius_A", ""),
            }
        )
    return rows


def plot_case(case: dict, models: dict[str, d4.LiftedControlModel], rollouts: dict[tuple[str, str], dict], fig_dir: Path) -> str:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 7.6), dpi=180, sharex=True)
    for model_name in MODEL_NAMES:
        rollout = rollouts[(case["case"], model_name)]
        t = rollout["time"]
        states = rollout["states"]
        v = rollout["v"]
        label = model_name
        if model_name == "pruned multi-step":
            label = f"{model_name} ({models[model_name].meta['kept_observables']}/{models[model_name].meta['full_observable_dim']})"
        axes[0].plot(
            t,
            states[:, 0],
            lw=2.0,
            color=MODEL_COLORS[model_name],
            ls=MODEL_LINESTYLES[model_name],
            alpha=0.85,
            label=label,
        )
        axes[1].plot(t, states[:, 3], lw=2.0, color=MODEL_COLORS[model_name], ls=MODEL_LINESTYLES[model_name], alpha=0.85)
        axes[2].plot(t[:-1], v, lw=2.0, color=MODEL_COLORS[model_name], ls=MODEL_LINESTYLES[model_name], alpha=0.85)
    axes[0].axhline(1.0, color="0.15", lw=1.0, ls="--")
    axes[0].set_title(f"{case['case']}, D4 H1 controls=[u,u*sin(theta),u*cos(theta)]")
    axes[0].set_ylabel("y")
    axes[1].set_ylabel("v")
    axes[2].set_ylabel("u")
    axes[2].set_xlabel("time")
    for ax in axes:
        ax.grid(True, alpha=0.28)
    axes[0].legend(frameon=False, fontsize=7, ncols=2)
    fig.tight_layout()
    path = fig_dir / f"paper_models_{case['case']}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path.relative_to(exp.EXP_DIR).as_posix()


def save_case_rollouts(case: dict, rollouts: dict[tuple[str, str], dict], result_dir: Path) -> str:
    safe_case = six.safe_name(case["case"])
    out_path = result_dir / f"paper_model_rollouts_{safe_case}.npz"
    payload: dict[str, np.ndarray] = {}
    for model_name in MODEL_NAMES:
        key = model_name.lower().replace(" ", "_").replace("-", "_")
        rollout = rollouts[(case["case"], model_name)]
        payload[f"{key}_time"] = rollout["time"]
        payload[f"{key}_states"] = rollout["states"]
        payload[f"{key}_theta"] = rollout["theta"]
        payload[f"{key}_v"] = rollout["v"]
    payload["case"] = np.array(case["case"])
    payload["model_names"] = np.array(MODEL_NAMES)
    np.savez_compressed(out_path, **payload)
    return out_path.relative_to(exp.EXP_DIR).as_posix()


def write_report(
    result_dir: Path,
    cfg: exp.Config,
    ridge: float,
    closed_summary: list[dict],
    open_summary: list[dict],
    metadata: list[dict],
    prune_scan: list[dict],
    figure: str,
    elapsed: float,
) -> None:
    lines = [
        "# D4 H1 Paper Model Comparison",
        "",
        "- State observables: full D4 Fourier-state closure.",
        "- Control lift: `[v, v*sin(theta), v*cos(theta)]`.",
        "- Models: one-step, RLS, multi-step, and pruned multi-step.",
        f"- One-step L2 coefficient: `{ridge:g}`.",
        f"- Horizon: `{cfg.model_horizon}`.",
        f"- MPC steps: `{cfg.mpc_steps}`.",
        f"- Control penalty R: `{cfg.v_penalty:g}`.",
        f"- Runtime: `{elapsed:.1f}` seconds.",
        "",
        "## Model Dimensions",
        "",
        "| model | observables kept | full observables | pruned | control dim | notes |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in metadata:
        notes = ""
        if row["model"] == "RLS":
            notes = (
                f"gamma={row['rls_gamma']}, ridge={row['rls_ridge_beta']}, "
                f"iters={row['rls_iterations_run']}, rho(A)={float(row['spectral_radius_A']):.4g}"
            )
        elif row["model"] == "pruned multi-step":
            notes = (
                f"fit={row['fit_type']}, l2={row['l2_beta']}, l1={row['l1_tau']}, "
                f"threshold={float(row['prune_threshold']):.4g}"
            )
        elif row["model"] == "multi-step":
            notes = f"fit={row['fit_type']}, l2={row['l2_beta']}, l1={row['l1_tau']}"
        elif row["model"] == "one-step":
            notes = f"fit={row['fit_type']}, l2={row['l2_beta']}"
        lines.append(
            f"| {row['model']} | {row['kept_observables']} | {row['full_observable_dim']} | "
            f"{row['pruned_observables']} | {row['control_dim']} | {notes} |"
        )
    lines.extend(
        [
            "",
            f"## Held-Out Open-Loop Prediction At H={cfg.model_horizon}",
            "",
            "| model | y RMSE | state RMSE | u RMSE |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in open_summary:
        lines.append(f"| {row['model']} | {row['y_rmse']:.6g} | {row['state_rmse']:.6g} | {row['u_rmse']:.6g} |")
    lines.extend(
        [
            "",
            "## Closed-Loop Six-Case Summary",
            "",
            "| model | cases | mean RMS y error | median RMS y error | mean final abs y error | mean abs v | max abs v |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in closed_summary:
        lines.append(
            f"| {row['model']} | {row['cases']} | {row['mean_rms_y_error']:.6g} | "
            f"{row['median_rms_y_error']:.6g} | {row['mean_final_abs_y_error']:.6g} | "
            f"{row['mean_abs_v']:.6g} | {row['max_abs_v']:.6g} |"
        )
    selected = [row for row in prune_scan if int(row["acceptable"]) == 1]
    if selected:
        best = max(selected, key=lambda row: (row["pruned_observables"], row["threshold"]))
        lines.extend(
            [
                "",
                "## Pruning Selection",
                "",
                f"Selected threshold `{best['threshold']:.6g}` kept `{best['kept_observables']}` of "
                f"`{best['kept_observables'] + best['pruned_observables']}` observables and pruned "
                f"`{best['pruned_observables']}`. H-step y-RMSE changed from "
                f"`{best['base_horizon_y_rmse']:.6g}` to `{best['pruned_horizon_y_rmse']:.6g}`.",
            ]
        )
    lines.extend(["", "Figure:", "", f"- `{figure}`", ""])
    lines.extend(
        [
            "CSV outputs:",
            "",
            "- `paper_model_closed_loop_metrics.csv`",
            "- `paper_model_closed_loop_summary.csv`",
            "- `paper_model_open_loop_prediction_metrics.csv`",
            "- `paper_model_open_loop_final_horizon_summary.csv`",
            "- `paper_model_metadata.csv`",
            "- `paper_model_prune_scan.csv`",
            "- `paper_model_figures.csv`",
        ]
    )
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "paper_model_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=40)
    parser.add_argument("--mpc-steps", type=int, default=500)
    parser.add_argument("--v-penalty", type=float, default=1e-2)
    parser.add_argument("--train-trajectories", type=int, default=900)
    parser.add_argument("--test-trajectories", type=int, default=240)
    parser.add_argument("--trajectory-buffer", type=int, default=60)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--case-set", choices=("base", "expanded", "near_above"), default="base")
    parser.add_argument("--ridge", type=float, default=5e-3)
    parser.add_argument(
        "--prune-threshold-values",
        type=parse_float_values,
        default=parse_float_values("1e-5,3e-5,1e-4,3e-4,1e-3,2e-3,3e-3,5e-3,8e-3,1e-2,2e-2,3e-2,5e-2"),
    )
    parser.add_argument("--prune-max-relative-y-rmse-increase", type=float, default=0.05)
    parser.add_argument("--prune-max-absolute-y-rmse-increase", type=float, default=5e-4)
    parser.add_argument("--rls-gamma", type=float, default=0.005)
    parser.add_argument(
        "--rls-ridge",
        type=float,
        default=0.0,
        help="Optional L2 penalty used in the RLS initialization and shifted-refit updates.",
    )
    parser.add_argument("--rls-max-iter", type=int, default=200)
    parser.add_argument("--rls-rel-fixed-tol", type=float, default=1e-3)
    parser.add_argument(
        "--multistep-fit",
        choices=("ridge", "elastic-net"),
        default="ridge",
        help="Fit used for the direct multi-step model before pruning.",
    )
    parser.add_argument(
        "--elastic-beta",
        type=float,
        default=None,
        help="Elastic-net L2 coefficient. Defaults to --ridge when omitted.",
    )
    parser.add_argument(
        "--elastic-tau",
        type=float,
        default=0.0,
        help="Elastic-net L1 coefficient for the direct multi-step model.",
    )
    parser.add_argument("--elastic-max-iter", type=int, default=3000)
    parser.add_argument("--elastic-tol", type=float, default=1e-7)
    parser.add_argument("--plot-case", default="far_below_rest_phase2")
    parser.add_argument("--output-tag", default="H40_R1em2_base")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result_dir = BASE_RESULT_DIR / args.output_tag
    fig_dir = BASE_FIG_DIR / args.output_tag
    result_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    cfg = exp.Config(
        train_trajectories=args.train_trajectories,
        test_trajectories=args.test_trajectories,
        trajectory_steps=args.horizon + args.trajectory_buffer,
        model_horizon=args.horizon,
        mpc_steps=args.mpc_steps,
        v_penalty=args.v_penalty,
        seed=args.seed,
        ridge=args.ridge,
        elastic_beta=args.ridge if args.elastic_beta is None else args.elastic_beta,
        elastic_tau=args.elastic_tau,
        elastic_max_iter=args.elastic_max_iter,
        elastic_tol=args.elastic_tol,
    )
    rng = np.random.default_rng(cfg.seed)
    print("Generating shared train/test data...", flush=True)
    train = exp.generate_dataset(rng, cfg.train_trajectories, cfg.trajectory_steps, cfg.dt, cfg.v_train_amp)
    test = exp.generate_dataset(rng, cfg.test_trajectories, cfg.trajectory_steps, cfg.dt, cfg.v_train_amp)
    train_windows = exp.make_windows(train, cfg.model_horizon)
    test_windows = exp.make_windows(test, cfg.model_horizon)

    print("Fitting one-step ridge...", flush=True)
    one = d4.fit_one_step(train_windows, cfg, CONTROL_MODE)
    one.meta.update({"fit_type": "ridge", "l2_beta": float(cfg.ridge), "l1_tau": 0.0})
    if args.multistep_fit == "elastic-net":
        print("Fitting direct multi-step elastic-net...", flush=True)
        multi = d4.fit_multistep_elastic_net(train_windows, cfg, CONTROL_MODE)
    else:
        print("Fitting direct multi-step ridge...", flush=True)
        multi = d4.fit_multistep_ridge(train_windows, cfg, CONTROL_MODE)
    multi.meta.update(
        {
            "fit_type": args.multistep_fit,
            "l2_beta": float(cfg.elastic_beta if args.multistep_fit == "elastic-net" else cfg.ridge),
            "l1_tau": float(cfg.elastic_tau if args.multistep_fit == "elastic-net" else 0.0),
        }
    )
    print("Selecting pruned multi-step model...", flush=True)
    pruned, prune_scan = select_pruned_model(
        multi,
        test_windows,
        cfg,
        args.prune_threshold_values,
        args.prune_max_relative_y_rmse_increase,
        args.prune_max_absolute_y_rmse_increase,
    )
    print(
        "Selected prune threshold "
        f"{pruned.meta['prune_threshold']:g}; kept {pruned.meta['kept_observables']} / "
        f"{pruned.meta['full_observable_dim']}.",
        flush=True,
    )
    pruned.meta.update(
        {
            "fit_type": args.multistep_fit,
            "l2_beta": float(cfg.elastic_beta if args.multistep_fit == "elastic-net" else cfg.ridge),
            "l1_tau": float(cfg.elastic_tau if args.multistep_fit == "elastic-net" else 0.0),
        }
    )
    print("Fitting RLS baseline...", flush=True)
    rls = fit_rls_model(
        train_windows,
        cfg,
        CONTROL_MODE,
        args.rls_gamma,
        args.rls_max_iter,
        args.rls_rel_fixed_tol,
        args.rls_ridge,
    )
    rls.meta.update({"fit_type": "RLS", "l2_beta": float(args.rls_ridge), "l1_tau": 0.0})

    models = {
        "one-step": one,
        "RLS": rls,
        "multi-step": multi,
        "pruned multi-step": pruned,
    }

    pred_rows = prediction_rows(models, test_windows, cfg)
    open_summary = summarize_open_loop(pred_rows, cfg.model_horizon)

    case_defs = six.cases(args.case_set)
    plot_case_def = next((case for case in case_defs if case["case"] == args.plot_case), case_defs[0])
    all_metrics: list[dict] = []
    rollouts: dict[tuple[str, str], dict] = {}
    for case in case_defs:
        for model_name, model in models.items():
            print(f"Closed loop: {model_name} / {case['case']}", flush=True)
            rollout = d4.run_closed_loop(model, case["x0"], case["theta0"], cfg)
            rollouts[(case["case"], model_name)] = rollout
            row = six.metric_row(case, model_name, rollout, cfg, CONTROL_MODE)
            row["ridge"] = (
                args.ridge
                if model_name == "one-step"
                else args.rls_ridge
                if model_name == "RLS"
                else (cfg.elastic_beta if args.multistep_fit == "elastic-net" else args.ridge)
            )
            all_metrics.append(row)

    closed_summary = summarize_closed_loop(all_metrics)
    metadata = model_metadata_rows(models, cfg, args.ridge)
    figure = plot_case(plot_case_def, models, rollouts, fig_dir)
    rollout_file = save_case_rollouts(plot_case_def, rollouts, result_dir)
    elapsed = time.perf_counter() - start

    write_csv(result_dir / "paper_model_closed_loop_metrics.csv", all_metrics)
    write_csv(result_dir / "paper_model_closed_loop_summary.csv", closed_summary)
    write_csv(result_dir / "paper_model_open_loop_prediction_metrics.csv", pred_rows)
    write_csv(result_dir / "paper_model_open_loop_final_horizon_summary.csv", open_summary)
    write_csv(result_dir / "paper_model_metadata.csv", metadata)
    write_csv(result_dir / "paper_model_prune_scan.csv", prune_scan)
    write_csv(result_dir / "paper_model_figures.csv", [{"case": plot_case_def["case"], "figure": figure, "rollout_file": rollout_file}])
    (result_dir / "paper_model_metadata.json").write_text(
        json.dumps({name: model.meta for name, model in models.items()}, indent=2),
        encoding="utf-8",
    )
    write_report(result_dir, cfg, args.ridge, closed_summary, open_summary, metadata, prune_scan, figure, elapsed)
    print(f"Wrote paper model comparison to {result_dir}", flush=True)
    print(f"Wrote representative figure to {exp.EXP_DIR / figure}", flush=True)
    print(f"Elapsed: {elapsed:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
