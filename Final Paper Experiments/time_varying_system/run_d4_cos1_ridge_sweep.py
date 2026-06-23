#!/usr/bin/env python3
"""Ridge sweep for the D4 six-case [v, v*cos(theta)] MPC experiment."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import time

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np

import run_d4_cos1_control_six_cases as six
import run_experiment as exp
import run_phase_lifted_control_experiment as d4


BASE_RESULT_DIR = exp.RESULT_DIR / "d4_cos1_ridge_sweep"
BASE_FIG_DIR = exp.FIG_DIR / "d4_cos1_ridge_sweep"
CONTROL_MODE = d4.COS1_CONTROL_MODE
MODEL_NAMES = ("one-step", "multi-step ridge")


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


def prediction_rows(ridge: float, models: dict[str, d4.LiftedControlModel], windows: exp.WindowData, cfg: exp.Config) -> list[dict]:
    rows = []
    horizons = tuple(h for h in (1, 5, 10, 20, cfg.model_horizon) if h <= cfg.model_horizon)
    for model_name, model in models.items():
        pred = d4.predict(model, windows.x0, windows.theta0, windows.v[:, : cfg.model_horizon], cfg)
        err = pred - windows.future[:, : cfg.model_horizon, :]
        for horizon in horizons:
            hidx = horizon - 1
            rows.append(
                {
                    "ridge": ridge,
                    "control_mode": CONTROL_MODE,
                    "model": model_name,
                    "horizon": horizon,
                    "state_rmse": float(np.sqrt(np.mean(err[:, hidx, :] ** 2))),
                    "y_rmse": float(np.sqrt(np.mean(err[:, hidx, 0] ** 2))),
                    "u_rmse": float(np.sqrt(np.mean(err[:, hidx, 3] ** 2))),
                }
            )
    return rows


def summarize_by_ridge(pair_rows: list[dict]) -> list[dict]:
    rows = []
    for ridge in sorted({row["ridge"] for row in pair_rows}):
        subset = [row for row in pair_rows if row["ridge"] == ridge]
        deltas = np.array([row["delta_rms_y_error_multi_minus_one"] for row in subset], dtype=float)
        one = np.array([row["one_step_rms_y_error"] for row in subset], dtype=float)
        multi = np.array([row["multi_step_ridge_rms_y_error"] for row in subset], dtype=float)
        rows.append(
            {
                "ridge": ridge,
                "cases": len(subset),
                "multi_step_ridge_wins_rms": int(np.count_nonzero(deltas < 0.0)),
                "mean_one_step_rms_y_error": float(np.mean(one)),
                "mean_multi_step_ridge_rms_y_error": float(np.mean(multi)),
                "mean_delta_rms_y_error_multi_minus_one": float(np.mean(deltas)),
                "mean_one_step_final_abs_y_error": float(np.mean([row["one_step_final_abs_y_error"] for row in subset])),
                "mean_multi_step_ridge_final_abs_y_error": float(
                    np.mean([row["multi_step_ridge_final_abs_y_error"] for row in subset])
                ),
                "mean_y_trajectory_rmse_between_models": float(
                    np.mean([row["y_trajectory_rmse_between_models"] for row in subset])
                ),
                "mean_v_trajectory_rmse": float(np.mean([row["v_trajectory_rmse"] for row in subset])),
                "mean_first_v_abs_difference": float(
                    np.mean([abs(row["first_v_difference_multi_minus_one"]) for row in subset])
                ),
            }
        )
    return rows


def summarize_prediction_at_final(pred_rows: list[dict], horizon: int) -> list[dict]:
    rows = []
    for ridge in sorted({row["ridge"] for row in pred_rows}):
        for model_name in MODEL_NAMES:
            subset = [
                row
                for row in pred_rows
                if row["ridge"] == ridge and row["model"] == model_name and row["horizon"] == horizon
            ]
            if not subset:
                continue
            row = subset[0]
            rows.append(
                {
                    "ridge": ridge,
                    "model": model_name,
                    "horizon": horizon,
                    "state_rmse": row["state_rmse"],
                    "y_rmse": row["y_rmse"],
                    "u_rmse": row["u_rmse"],
                }
            )
    return rows


def plot_selected_case(
    fig_dir: Path,
    plot_case: str,
    rollouts: dict[tuple[float, str], dict],
    plot_ridges: list[float],
) -> str:
    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        plot_ridges[0]: "#3366aa",
        plot_ridges[-1]: "#bb4433",
    }
    if len(plot_ridges) > 2:
        palette = plt.get_cmap("viridis")
        colors = {ridge: palette(idx / max(1, len(plot_ridges) - 1)) for idx, ridge in enumerate(plot_ridges)}
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 7.6), dpi=180, sharex=True)
    for ridge in plot_ridges:
        for model_name, linestyle in (("one-step", "-"), ("multi-step ridge", "--")):
            rollout = rollouts[(ridge, model_name)]
            time_grid = rollout["time"]
            states = rollout["states"]
            controls = rollout["v"]
            label = f"{model_name}, ridge={ridge:g}"
            axes[0].plot(time_grid, states[:, 0], lw=2.0, color=colors[ridge], ls=linestyle, label=label)
            axes[1].plot(time_grid, states[:, 3], lw=2.0, color=colors[ridge], ls=linestyle)
            axes[2].plot(time_grid[:-1], controls, lw=2.0, color=colors[ridge], ls=linestyle)
    axes[0].axhline(1.0, color="0.15", lw=1.0, ls=":")
    axes[0].set_title(f"D4 [v, v*cos(theta)] ridge sweep: {plot_case}")
    axes[0].set_ylabel("y")
    axes[1].set_ylabel("u")
    axes[2].set_ylabel("v")
    axes[2].set_xlabel("time")
    for ax in axes:
        ax.grid(True, alpha=0.28)
    axes[0].legend(frameon=False, fontsize=7, ncols=2)
    fig.tight_layout()
    path = fig_dir / f"{six.safe_name(plot_case)}_ridges_{'_'.join(f'{ridge:g}' for ridge in plot_ridges)}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path.relative_to(exp.EXP_DIR))


def write_report(
    result_dir: Path,
    cfg: exp.Config,
    ridges: list[float],
    closed_summary: list[dict],
    final_pred_summary: list[dict],
    elapsed: float,
    plotted_figure: str | None,
) -> None:
    pred_by_key = {(row["ridge"], row["model"]): row for row in final_pred_summary}
    lines = [
        "# D4 Cos1 Ridge Sweep",
        "",
        "- State observables: full D4 Fourier-state closure.",
        "- Control lift: `[v, v*cos(theta)]`.",
        "- Missing control lift: `v*sin(theta)`.",
        "- Models: one-step ridge and direct multi-step ridge.",
        f"- Ridge values: `{', '.join(f'{value:g}' for value in ridges)}`.",
        f"- Horizon: `{cfg.model_horizon}`.",
        f"- MPC steps: `{cfg.mpc_steps}`.",
        f"- Control penalty R: `{cfg.v_penalty:g}`.",
        f"- Training trajectories: `{cfg.train_trajectories}`.",
        f"- Runtime: `{elapsed:.1f}` seconds.",
        "",
        "## Closed-Loop Six-Case Summary",
        "",
        "| ridge | wins | one-step RMSE | multi-step RMSE | delta multi-one | one final | multi final | y disagreement | v RMSE |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in closed_summary:
        lines.append(
            f"| {row['ridge']:.6g} | {row['multi_step_ridge_wins_rms']}/{row['cases']} | "
            f"{row['mean_one_step_rms_y_error']:.6g} | {row['mean_multi_step_ridge_rms_y_error']:.6g} | "
            f"{row['mean_delta_rms_y_error_multi_minus_one']:.6g} | "
            f"{row['mean_one_step_final_abs_y_error']:.6g} | "
            f"{row['mean_multi_step_ridge_final_abs_y_error']:.6g} | "
            f"{row['mean_y_trajectory_rmse_between_models']:.6g} | {row['mean_v_trajectory_rmse']:.6g} |"
        )
    lines.extend(
        [
            "",
            f"## Held-Out Open-Loop Prediction At H={cfg.model_horizon}",
            "",
            "| ridge | one-step y RMSE | multi-step y RMSE | one-step state RMSE | multi-step state RMSE |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for ridge in sorted({row["ridge"] for row in final_pred_summary}):
        one = pred_by_key[(ridge, "one-step")]
        multi = pred_by_key[(ridge, "multi-step ridge")]
        lines.append(
            f"| {ridge:.6g} | {one['y_rmse']:.6g} | {multi['y_rmse']:.6g} | "
            f"{one['state_rmse']:.6g} | {multi['state_rmse']:.6g} |"
        )
    lines.extend(
        [
            "",
            "CSV outputs:",
            "",
            "- `closed_loop_metrics.csv`",
            "- `closed_loop_pairwise.csv`",
            "- `closed_loop_summary_by_ridge.csv`",
            "- `open_loop_prediction_metrics.csv`",
            "- `open_loop_final_horizon_summary.csv`",
        ]
    )
    if plotted_figure is not None:
        lines.extend(["", "Figure:", "", f"- `{plotted_figure}`"])
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "report.md").write_text("\n".join(lines) + "\n")


def parse_ridge_values(text: str) -> list[float]:
    return [float(item) for item in text.split(",") if item.strip()]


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
    parser.add_argument(
        "--ridge-values",
        type=parse_ridge_values,
        default=parse_ridge_values("1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,5e-3,8e-3,1e-2,3e-2,1e-1"),
    )
    parser.add_argument("--plot-case", default="below_falling_wrong_u_phase2")
    parser.add_argument("--plot-ridge-values", type=parse_ridge_values, default=parse_ridge_values("5e-3,8e-3"))
    parser.add_argument("--output-tag", default="H40_R1em2_base")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result_dir = BASE_RESULT_DIR / args.output_tag
    fig_dir = BASE_FIG_DIR / args.output_tag
    result_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    base_cfg = exp.Config(
        train_trajectories=args.train_trajectories,
        test_trajectories=args.test_trajectories,
        trajectory_steps=args.horizon + args.trajectory_buffer,
        model_horizon=args.horizon,
        mpc_steps=args.mpc_steps,
        v_penalty=args.v_penalty,
        seed=args.seed,
    )
    rng = np.random.default_rng(base_cfg.seed)
    print("Generating shared train/test data...", flush=True)
    train = exp.generate_dataset(rng, base_cfg.train_trajectories, base_cfg.trajectory_steps, base_cfg.dt, base_cfg.v_train_amp)
    test = exp.generate_dataset(rng, base_cfg.test_trajectories, base_cfg.trajectory_steps, base_cfg.dt, base_cfg.v_train_amp)
    train_windows = exp.make_windows(train, base_cfg.model_horizon)
    test_windows = exp.make_windows(test, base_cfg.model_horizon)
    case_defs = six.cases(args.case_set)

    all_metrics: list[dict] = []
    all_pairs: list[dict] = []
    all_pred: list[dict] = []
    selected_rollouts: dict[tuple[float, str], dict] = {}
    for ridge in args.ridge_values:
        cfg = exp.Config(
            train_trajectories=args.train_trajectories,
            test_trajectories=args.test_trajectories,
            trajectory_steps=args.horizon + args.trajectory_buffer,
            model_horizon=args.horizon,
            mpc_steps=args.mpc_steps,
            v_penalty=args.v_penalty,
            seed=args.seed,
            ridge=ridge,
        )
        print(f"\nFitting ridge={ridge:g}...", flush=True)
        models = {
            "one-step": d4.fit_one_step(train_windows, cfg, CONTROL_MODE),
            "multi-step ridge": d4.fit_multistep_ridge(train_windows, cfg, CONTROL_MODE),
        }
        all_pred.extend(prediction_rows(ridge, models, test_windows, cfg))
        rollouts: dict[tuple[str, str], dict] = {}
        metrics: list[dict] = []
        for case in case_defs:
            for model_name, model in models.items():
                print(f"Closed loop: ridge={ridge:g} / {model_name} / {case['case']}", flush=True)
                rollout = d4.run_closed_loop(model, case["x0"], case["theta0"], cfg)
                rollouts[(case["case"], model_name)] = rollout
                if case["case"] == args.plot_case and any(np.isclose(ridge, value) for value in args.plot_ridge_values):
                    selected_rollouts[(ridge, model_name)] = rollout
                row = six.metric_row(case, model_name, rollout, cfg, CONTROL_MODE)
                row["ridge"] = ridge
                metrics.append(row)
        pairs = six.pair_rows(metrics, rollouts)
        for row in pairs:
            row["ridge"] = ridge
        all_metrics.extend(metrics)
        all_pairs.extend(pairs)

    closed_summary = summarize_by_ridge(all_pairs)
    final_pred_summary = summarize_prediction_at_final(all_pred, base_cfg.model_horizon)
    elapsed = time.perf_counter() - start
    plotted_figure = None
    if args.plot_case:
        missing = [
            (ridge, model_name)
            for ridge in args.plot_ridge_values
            for model_name in MODEL_NAMES
            if (ridge, model_name) not in selected_rollouts
        ]
        if missing:
            print(f"Skipping plot; missing selected rollouts: {missing}", flush=True)
        else:
            plotted_figure = plot_selected_case(fig_dir, args.plot_case, selected_rollouts, args.plot_ridge_values)
    write_csv(result_dir / "closed_loop_metrics.csv", all_metrics)
    write_csv(result_dir / "closed_loop_pairwise.csv", all_pairs)
    write_csv(result_dir / "closed_loop_summary_by_ridge.csv", closed_summary)
    write_csv(result_dir / "open_loop_prediction_metrics.csv", all_pred)
    write_csv(result_dir / "open_loop_final_horizon_summary.csv", final_pred_summary)
    write_report(result_dir, base_cfg, args.ridge_values, closed_summary, final_pred_summary, elapsed, plotted_figure)
    print(f"Wrote results to {result_dir}", flush=True)
    if plotted_figure is not None:
        print(f"Wrote figure to {exp.EXP_DIR / plotted_figure}", flush=True)
    print(f"Elapsed: {elapsed:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
