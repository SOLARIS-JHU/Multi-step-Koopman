#!/usr/bin/env python3
"""D4 MPC diagnostic with control lift [v, v*cos(theta)].

This deliberately omits v*sin(theta) while keeping full D4 state observables.
The missing v*sin(theta) term is needed for one-step closure of u*sin(theta),
so the selected cases use phases with |sin(theta)| = 1.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import time

import numpy as np

import run_experiment as exp
import run_c2_relay_pruned_observable_mpc as relay
import run_phase_lifted_control_experiment as d4

os.environ.setdefault("MPLCONFIGDIR", str(exp.EXP_DIR / ".matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt


CONTROL_MODE_ALIASES = {
    "cos1": d4.COS1_CONTROL_MODE,
    "sin1": d4.SIN1_CONTROL_MODE,
}
RESULT_DIR = exp.RESULT_DIR / "d4_cos1_control_six_cases"
FIG_DIR = exp.FIG_DIR / "d4_cos1_control_six_cases"
MODEL_NAMES = ("one-step", "multi-step ridge")
MODEL_COLORS = {"one-step": "#3366aa", "multi-step ridge": "#bb4433"}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def phase_value(phase_index: int, phase_count: int = 8) -> float:
    return float(2.0 * np.pi * phase_index / phase_count)


def cases(case_set: str) -> list[dict]:
    designs = [
        (
            "far_below_rest",
            np.array([0.0, 0.0, 0.0, 0.0], dtype=float),
            "Large jump from y=0 with neutral actuator.",
        ),
        (
            "far_below_wrong_u",
            np.array([0.0, 0.0, 0.0, -0.35], dtype=float),
            "Large jump from y=0 with adverse negative actuator.",
        ),
        (
            "below_falling_wrong_u",
            np.array([0.80, -0.25, 0.0, -0.22], dtype=float),
            "Below target and moving away with adverse negative actuator.",
        ),
    ]
    if case_set in {"expanded", "near_above"}:
        designs.extend(
            [
                (
                    "near_target_wrong_u",
                    np.array([1.0, 0.0, 0.0, -0.22], dtype=float),
                    "At the target output but with adverse negative actuator state.",
                ),
                (
                    "above_target_rising",
                    np.array([1.12, 0.32, 0.12, 0.0], dtype=float),
                    "Above target and rising away with positive velocity and acceleration.",
                ),
            ]
        )
    if case_set == "near_above":
        designs = [item for item in designs if item[0] in {"near_target_wrong_u", "above_target_rising"}]
    out = []
    for family, x0, rationale in designs:
        for phase_index in (2, 6):
            theta0 = phase_value(phase_index)
            out.append(
                {
                    "family": family,
                    "case": f"{family}_phase{phase_index}",
                    "x0": x0.copy(),
                    "rationale": rationale,
                    "phase_index": phase_index,
                    "theta0": theta0,
                    "sin_theta0": float(np.sin(theta0)),
                    "cos_theta0": float(np.cos(theta0)),
                }
            )
    return out


def metric_row(case: dict, model_name: str, rollout: dict, cfg: exp.Config, control_mode: str) -> dict:
    states = rollout["states"]
    controls = rollout["v"]
    y_error = states[:, 0] - 1.0
    return {
        "case": case["case"],
        "family": case["family"],
        "model": model_name,
        "control_mode": control_mode,
        "phase_index": case["phase_index"],
        "theta0": case["theta0"],
        "sin_theta0": case["sin_theta0"],
        "cos_theta0": case["cos_theta0"],
        "y0": case["x0"][0],
        "ydot0": case["x0"][1],
        "yddot0": case["x0"][2],
        "u0": case["x0"][3],
        "horizon": cfg.model_horizon,
        "mpc_steps": cfg.mpc_steps,
        "commit_steps": rollout.get("commit_steps", 1),
        "v_penalty": cfg.v_penalty,
        "rms_y_error": float(np.sqrt(np.mean(y_error**2))),
        "mean_abs_y_error": float(np.mean(np.abs(y_error))),
        "final_abs_y_error": float(abs(y_error[-1])),
        "mean_abs_v": float(np.mean(np.abs(controls))),
        "max_abs_v": float(np.max(np.abs(controls))),
        "mean_abs_u": float(np.mean(np.abs(states[:, 3]))),
    }


def pair_rows(metrics: list[dict], rollouts: dict[tuple[str, str], dict]) -> list[dict]:
    by_key = {(row["case"], row["model"]): row for row in metrics}
    rows = []
    for case_name in sorted({row["case"] for row in metrics}):
        one = by_key[(case_name, "one-step")]
        multi = by_key[(case_name, "multi-step ridge")]
        r_one = rollouts[(case_name, "one-step")]
        r_multi = rollouts[(case_name, "multi-step ridge")]
        y_one = r_one["states"][:, 0]
        y_multi = r_multi["states"][:, 0]
        v_one = r_one["v"]
        v_multi = r_multi["v"]
        rows.append(
            {
                "case": case_name,
                "family": one["family"],
                "phase_index": one["phase_index"],
                "sin_theta0": one["sin_theta0"],
                "cos_theta0": one["cos_theta0"],
                "one_step_rms_y_error": one["rms_y_error"],
                "multi_step_ridge_rms_y_error": multi["rms_y_error"],
                "delta_rms_y_error_multi_minus_one": multi["rms_y_error"] - one["rms_y_error"],
                "one_step_final_abs_y_error": one["final_abs_y_error"],
                "multi_step_ridge_final_abs_y_error": multi["final_abs_y_error"],
                "y_trajectory_rmse_between_models": float(np.sqrt(np.mean((y_multi - y_one) ** 2))),
                "v_trajectory_rmse": float(np.sqrt(np.mean((v_multi - v_one) ** 2))),
                "first_v_difference_multi_minus_one": float(v_multi[0] - v_one[0]),
                "commit_steps": one["commit_steps"],
            }
        )
    return rows


def summarize(rows: list[dict], group_key: str | None = None) -> list[dict]:
    if group_key is None:
        groups = [("all", rows)]
        key_name = "group"
    else:
        groups = [(key, [row for row in rows if row[group_key] == key]) for key in sorted({row[group_key] for row in rows})]
        key_name = group_key
    out = []
    for key, subset in groups:
        deltas = np.array([row["delta_rms_y_error_multi_minus_one"] for row in subset], dtype=float)
        one = np.array([row["one_step_rms_y_error"] for row in subset], dtype=float)
        multi = np.array([row["multi_step_ridge_rms_y_error"] for row in subset], dtype=float)
        y_dis = np.array([row["y_trajectory_rmse_between_models"] for row in subset], dtype=float)
        out.append(
            {
                key_name: key,
                "cases": len(subset),
                "multi_step_ridge_wins_rms": int(np.count_nonzero(deltas < 0.0)),
                "mean_one_step_rms_y_error": float(np.mean(one)),
                "mean_multi_step_ridge_rms_y_error": float(np.mean(multi)),
                "mean_delta_rms_y_error_multi_minus_one": float(np.mean(deltas)),
                "best_delta_rms_y_error": float(np.min(deltas)),
                "worst_delta_rms_y_error": float(np.max(deltas)),
                "mean_y_trajectory_rmse_between_models": float(np.mean(y_dis)),
                "relative_y_trajectory_disagreement": float(np.mean(y_dis) / max(1e-12, np.mean(one))),
                "mean_v_trajectory_rmse": float(np.mean([row["v_trajectory_rmse"] for row in subset])),
                "mean_first_v_abs_difference": float(np.mean([abs(row["first_v_difference_multi_minus_one"]) for row in subset])),
            }
        )
    return out


def safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text)


def indices_without(feature_names: list[str]) -> np.ndarray:
    removed = {relay.FULL_NAMES.index(name) for name in feature_names}
    return np.array([idx for idx in range(len(relay.FULL_NAMES)) if idx not in removed], dtype=int)


def plot_case(row: dict, rollouts: dict[tuple[str, str], dict]) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    case_name = row["case"]
    fig, axes = plt.subplots(3, 1, figsize=(8.0, 7.2), dpi=180, sharex=True)
    for model_name in MODEL_NAMES:
        rollout = rollouts[(case_name, model_name)]
        time_grid = rollout["time"]
        states = rollout["states"]
        controls = rollout["v"]
        axes[0].plot(time_grid, states[:, 0], lw=2.0, color=MODEL_COLORS[model_name], label=model_name)
        axes[1].plot(time_grid, states[:, 3], lw=2.0, color=MODEL_COLORS[model_name])
        axes[2].plot(time_grid[:-1], controls, lw=2.0, color=MODEL_COLORS[model_name])
    axes[0].axhline(1.0, color="0.2", lw=1.0, ls="--")
    axes[0].set_title(f"{case_name} (delta {row['delta_rms_y_error_multi_minus_one']:.3g})")
    axes[0].set_ylabel("y")
    axes[1].set_ylabel("u")
    axes[2].set_ylabel("v")
    axes[2].set_xlabel("time")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = FIG_DIR / f"{safe_name(case_name)}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path.relative_to(exp.EXP_DIR))


def run_closed_loop_committed_d4(model: d4.LiftedControlModel, x0: np.ndarray, theta0: float, cfg: exp.Config, commit_steps: int) -> dict:
    x = x0.copy()
    theta = float(theta0)
    states = np.zeros((cfg.mpc_steps + 1, exp.NX), dtype=float)
    phases = np.zeros(cfg.mpc_steps + 1, dtype=float)
    controls = np.zeros(cfg.mpc_steps, dtype=float)
    states[0] = x
    phases[0] = theta
    target = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=float), cfg.model_horizon)
    step = 0
    while step < cfg.mpc_steps:
        z = d4.fourier_state_closure_features(x.reshape(1, -1), np.array([theta])).reshape(-1)
        f_eff, gmat, qstep, weights = d4.build_qp(model, theta, cfg)
        hvec = f_eff.T @ (weights * (model.e @ z - target))
        v_plan = exp.solve_box_qp(gmat, hvec, qstep, cfg.v_bound, None)
        for j in range(min(commit_steps, cfg.model_horizon, cfg.mpc_steps - step)):
            controls[step] = float(v_plan[j])
            x, theta = exp.rk4_step(x, theta, controls[step], cfg.dt)
            step += 1
            states[step] = x
            phases[step] = theta
    return {
        "time": np.arange(cfg.mpc_steps + 1) * cfg.dt,
        "states": states,
        "theta": phases,
        "v": controls,
        "commit_steps": commit_steps,
    }


def run_closed_loop_committed_relay(
    model: relay.Model,
    x0: np.ndarray,
    theta0: float,
    indices: np.ndarray,
    cfg: exp.Config,
    commit_steps: int,
) -> dict:
    x = x0.copy()
    theta = float(theta0)
    states = np.zeros((cfg.mpc_steps + 1, exp.NX), dtype=float)
    phases = np.zeros(cfg.mpc_steps + 1, dtype=float)
    controls = np.zeros(cfg.mpc_steps, dtype=float)
    states[0] = x
    phases[0] = theta
    target = np.tile(relay.TARGET_STATE, cfg.model_horizon)
    step = 0
    while step < cfg.mpc_steps:
        z = relay.selected_features(x.reshape(1, -1), np.array([theta]), indices).reshape(-1)
        f_eff, gmat, qstep, weights = relay.build_qp(model, theta, cfg)
        hvec = f_eff.T @ (weights * (model.e @ z - target))
        v_plan = exp.solve_box_qp(gmat, hvec, qstep, cfg.v_bound, None)
        for j in range(min(commit_steps, cfg.model_horizon, cfg.mpc_steps - step)):
            controls[step] = float(v_plan[j])
            x, theta = exp.rk4_step(x, theta, controls[step], cfg.dt)
            step += 1
            states[step] = x
            phases[step] = theta
    return {
        "time": np.arange(cfg.mpc_steps + 1) * cfg.dt,
        "states": states,
        "theta": phases,
        "v": controls,
        "commit_steps": commit_steps,
    }


def write_report(
    cfg: exp.Config,
    control_mode: str,
    removed_state_features: list[str],
    case_defs: list[dict],
    overall_summary: list[dict],
    family_summary: list[dict],
    pairs: list[dict],
    plotted: list[dict],
    elapsed: float,
) -> None:
    lines = [
        "# D4 Asymmetric-Control Six-Case MPC",
        "",
        "- State observables: full D4 Fourier-state closure",
        f"- Control mode: `{control_mode}`",
        f"- Control lift: {'`[v, v*cos(theta)]`' if control_mode == d4.COS1_CONTROL_MODE else '`[v, v*sin(theta)]`'}",
        f"- Missing control lift: {'`v*sin(theta)`' if control_mode == d4.COS1_CONTROL_MODE else '`v*cos(theta)`'}",
        f"- Removed state observables: {', '.join(f'`{name}`' for name in removed_state_features) if removed_state_features else 'none'}",
        f"- Horizon: {cfg.model_horizon}",
        f"- MPC steps: {cfg.mpc_steps}",
        f"- Commit steps before replanning: {pairs[0].get('commit_steps', 1) if pairs else 1}",
        f"- Control penalty `R`: {cfg.v_penalty:g}",
        f"- Runtime: {elapsed:.1f} seconds",
        "",
        "## Initial Conditions",
        "",
        "| case | x0 = [y, ydot, yddot, u] | theta0 | sin(theta0) | cos(theta0) | rationale |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for case in case_defs:
        x0 = case["x0"]
        lines.append(
            f"| {case['case']} | [{x0[0]:.3g}, {x0[1]:.3g}, {x0[2]:.3g}, {x0[3]:.3g}] | "
            f"{case['theta0']:.6g} | {case['sin_theta0']:.3g} | {case['cos_theta0']:.3g} | "
            f"{case['rationale']} |"
        )
    lines.extend(
        [
            "",
            "## Overall Summary",
            "",
            "| cases | ridge wins | one-step RMS | ridge RMS | delta RMS | y disagreement | v RMSE | first-v diff |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    row = overall_summary[0]
    lines.append(
        f"| {row['cases']} | {row['multi_step_ridge_wins_rms']}/{row['cases']} | "
        f"{row['mean_one_step_rms_y_error']:.6g} | {row['mean_multi_step_ridge_rms_y_error']:.6g} | "
        f"{row['mean_delta_rms_y_error_multi_minus_one']:.6g} | "
        f"{row['mean_y_trajectory_rmse_between_models']:.6g} | "
        f"{row['mean_v_trajectory_rmse']:.6g} | {row['mean_first_v_abs_difference']:.6g} |"
    )
    lines.extend(
        [
            "",
            "## Summary By Family",
            "",
            "| family | ridge wins | one-step RMS | ridge RMS | delta RMS | y disagreement | v RMSE |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in family_summary:
        lines.append(
            f"| {row['family']} | {row['multi_step_ridge_wins_rms']}/{row['cases']} | "
            f"{row['mean_one_step_rms_y_error']:.6g} | {row['mean_multi_step_ridge_rms_y_error']:.6g} | "
            f"{row['mean_delta_rms_y_error_multi_minus_one']:.6g} | "
            f"{row['mean_y_trajectory_rmse_between_models']:.6g} | {row['mean_v_trajectory_rmse']:.6g} |"
        )
    lines.extend(
        [
            "",
            "## Per Case",
            "",
            "| case | phase | one-step RMS | ridge RMS | delta RMS | y disagreement | v RMSE | first-v diff |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in sorted(pairs, key=lambda item: item["delta_rms_y_error_multi_minus_one"]):
        lines.append(
            f"| {row['case']} | {row['phase_index']} | {row['one_step_rms_y_error']:.6g} | "
            f"{row['multi_step_ridge_rms_y_error']:.6g} | {row['delta_rms_y_error_multi_minus_one']:.6g} | "
            f"{row['y_trajectory_rmse_between_models']:.6g} | {row['v_trajectory_rmse']:.6g} | "
            f"{row['first_v_difference_multi_minus_one']:.6g} |"
        )
    lines.extend(
        [
            "",
            "## Figures",
            "",
            "| case | figure |",
            "|---|---|",
        ]
    )
    for row in plotted:
        lines.append(f"| {row['case']} | `{row['figure']}` |")
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / "report.md").write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=40)
    parser.add_argument("--mpc-steps", type=int, default=500)
    parser.add_argument("--v-penalty", type=float, default=1e-2)
    parser.add_argument("--train-trajectories", type=int, default=900)
    parser.add_argument("--trajectory-buffer", type=int, default=60)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--control-mode", choices=sorted(CONTROL_MODE_ALIASES), default="cos1")
    parser.add_argument("--remove-state-features", nargs="*", default=[])
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--output-tag", type=str, default="")
    parser.add_argument("--case-set", choices=("base", "expanded", "near_above"), default="base")
    parser.add_argument("--commit-steps", type=int, default=1)
    return parser.parse_args()


def main() -> int:
    global RESULT_DIR, FIG_DIR
    args = parse_args()
    control_mode = CONTROL_MODE_ALIASES[args.control_mode]
    if args.control_mode != "cos1":
        RESULT_DIR = exp.RESULT_DIR / f"d4_{args.control_mode}_control_six_cases"
        FIG_DIR = exp.FIG_DIR / f"d4_{args.control_mode}_control_six_cases"
    if args.remove_state_features:
        suffix = "_remove_" + "_".join(safe_name(name) for name in args.remove_state_features)
        RESULT_DIR = exp.RESULT_DIR / f"d4_{args.control_mode}_control{suffix}_six_cases"
        FIG_DIR = exp.FIG_DIR / f"d4_{args.control_mode}_control{suffix}_six_cases"
    if args.output_tag:
        RESULT_DIR = RESULT_DIR / args.output_tag
        FIG_DIR = FIG_DIR / args.output_tag
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    cfg = exp.Config(
        train_trajectories=args.train_trajectories,
        trajectory_steps=args.horizon + args.trajectory_buffer,
        model_horizon=args.horizon,
        mpc_steps=args.mpc_steps,
        v_penalty=args.v_penalty,
        seed=args.seed,
    )
    rng = np.random.default_rng(cfg.seed)
    print("Generating training data...")
    train = exp.generate_dataset(rng, cfg.train_trajectories, cfg.trajectory_steps, cfg.dt, cfg.v_train_amp)
    windows = exp.make_windows(train, cfg.model_horizon)
    print(f"Training windows: {windows.x0.shape[0]}")
    print(f"Fitting D4 models with control mode {control_mode}...")
    if args.remove_state_features:
        relay.CONTROL_MODE = control_mode
        indices = indices_without(args.remove_state_features)
        models = {
            "one-step": relay.fit_one_step_model(windows, cfg, indices),
            "multi-step ridge": relay.fit_multistep_ridge_model(windows, cfg, indices),
        }
        if args.commit_steps == 1:
            run_closed_loop = lambda model, x0, theta0: relay.run_closed_loop(model, x0, theta0, indices, cfg)
        else:
            run_closed_loop = lambda model, x0, theta0: run_closed_loop_committed_relay(
                model, x0, theta0, indices, cfg, args.commit_steps
            )
    else:
        models = {
            "one-step": d4.fit_one_step(windows, cfg, control_mode),
            "multi-step ridge": d4.fit_multistep_ridge(windows, cfg, control_mode),
        }
        if args.commit_steps == 1:
            run_closed_loop = lambda model, x0, theta0: d4.run_closed_loop(model, x0, theta0, cfg)
        else:
            run_closed_loop = lambda model, x0, theta0: run_closed_loop_committed_d4(
                model, x0, theta0, cfg, args.commit_steps
            )
    case_defs = cases(args.case_set)
    metrics: list[dict] = []
    rollouts: dict[tuple[str, str], dict] = {}
    for case in case_defs:
        for model_name, model in models.items():
            print(f"Closed loop: {model_name} / {case['case']}")
            rollout = run_closed_loop(model, case["x0"], case["theta0"])
            rollouts[(case["case"], model_name)] = rollout
            metrics.append(metric_row(case, model_name, rollout, cfg, control_mode))
    pairs = pair_rows(metrics, rollouts)
    overall_summary = summarize(pairs)
    family_summary = summarize(pairs, "family")
    plotted = []
    if not args.skip_plots:
        for row in sorted(pairs, key=lambda item: item["delta_rms_y_error_multi_minus_one"]):
            row_with_figure = dict(row)
            row_with_figure["figure"] = plot_case(row, rollouts)
            plotted.append(row_with_figure)
    write_csv(RESULT_DIR / "mpc_metrics.csv", metrics)
    write_csv(RESULT_DIR / "mpc_pairwise.csv", pairs)
    write_csv(RESULT_DIR / "summary_overall.csv", overall_summary)
    write_csv(RESULT_DIR / "summary_by_family.csv", family_summary)
    write_csv(RESULT_DIR / "figures.csv", plotted)
    elapsed = time.perf_counter() - start
    write_report(cfg, control_mode, args.remove_state_features, case_defs, overall_summary, family_summary, pairs, plotted, elapsed)
    print(f"Wrote results to {RESULT_DIR}")
    print(f"Wrote figures to {FIG_DIR}")
    print(f"Elapsed: {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
