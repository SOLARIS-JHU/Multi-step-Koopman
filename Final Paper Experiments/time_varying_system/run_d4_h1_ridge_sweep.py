#!/usr/bin/env python3
"""Ridge sweep for D4 with control lift [v, v*sin(theta), v*cos(theta)]."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np

import run_d4_cos1_control_six_cases as six
import run_d4_cos1_ridge_sweep as cos_sweep
import run_experiment as exp
import run_phase_lifted_control_experiment as d4

os.environ.setdefault("MPLCONFIGDIR", str(exp.EXP_DIR / ".matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt


CONTROL_MODE = "phase-lifted-control-h1"
BASE_RESULT_DIR = exp.RESULT_DIR / "d4_h1_ridge_sweep"
BASE_FIG_DIR = exp.FIG_DIR / "d4_h1_ridge_sweep"
MODEL_NAMES = ("one-step", "multi-step ridge")
MODEL_COLORS = {"one-step": "#3366aa", "multi-step ridge": "#bb4433"}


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
            if subset:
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


def plot_case(ridge: float, case: dict, rollouts: dict[tuple[str, str], dict], fig_dir: Path) -> str:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(8.2, 7.4), dpi=180, sharex=True)
    for model_name in MODEL_NAMES:
        rollout = rollouts[(case["case"], model_name)]
        t = rollout["time"]
        states = rollout["states"]
        v = rollout["v"]
        axes[0].plot(t, states[:, 0], lw=2.0, color=MODEL_COLORS[model_name], alpha=0.6, label=model_name)
        axes[1].plot(t, states[:, 3], lw=2.0, color=MODEL_COLORS[model_name], alpha=0.6)
        axes[2].plot(t[:-1], v, lw=2.0, color=MODEL_COLORS[model_name], alpha=0.6)
    axes[0].axhline(1.0, color="0.15", lw=1.0, ls="--")
    axes[0].set_title(f"{case['case']}, ridge={ridge:g}, controls=[v,v*sin,v*cos]")
    axes[0].set_ylabel("y")
    axes[1].set_ylabel("u")
    axes[2].set_ylabel("v")
    axes[2].set_xlabel("time")
    for ax in axes:
        ax.grid(True, alpha=0.28)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    ridge_label = f"{ridge:g}".replace(".", "p")
    path = fig_dir / f"ridge_{ridge_label}_{case['case']}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path.relative_to(exp.EXP_DIR))


def write_report(
    result_dir: Path,
    cfg: exp.Config,
    ridges: list[float],
    closed_summary: list[dict],
    final_pred_summary: list[dict],
    figure_rows: list[dict],
) -> None:
    pred_by_key = {(row["ridge"], row["model"]): row for row in final_pred_summary}
    lines = [
        "# D4 H1-Control Ridge Sweep",
        "",
        "- State observables: full D4 Fourier-state closure.",
        "- Control lift: `[v, v*sin(theta), v*cos(theta)]`.",
        "- Models: one-step ridge and direct multi-step ridge.",
        f"- Ridge values: `{', '.join(f'{value:g}' for value in ridges)}`.",
        f"- Horizon: `{cfg.model_horizon}`.",
        f"- MPC steps: `{cfg.mpc_steps}`.",
        f"- Control penalty R: `{cfg.v_penalty:g}`.",
        f"- Training trajectories: `{cfg.train_trajectories}`.",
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
    lines.extend(["", "## Figures", "", "| ridge | case | figure |", "|---:|---|---|"])
    for row in figure_rows:
        lines.append(f"| {row['ridge']:.6g} | {row['case']} | `{row['figure']}` |")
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
            "- `figures.csv`",
        ]
    )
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
    parser.add_argument("--ridge-values", type=parse_ridge_values, default=parse_ridge_values("1e-3,3e-3,5e-3,8e-3"))
    parser.add_argument("--plot-case", default="far_below_rest_phase2")
    parser.add_argument("--output-tag", default="H40_R1em2_base")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result_dir = BASE_RESULT_DIR / args.output_tag
    fig_dir = BASE_FIG_DIR / args.output_tag
    cfg_base = exp.Config(
        train_trajectories=args.train_trajectories,
        test_trajectories=args.test_trajectories,
        trajectory_steps=args.horizon + args.trajectory_buffer,
        model_horizon=args.horizon,
        mpc_steps=args.mpc_steps,
        v_penalty=args.v_penalty,
        seed=args.seed,
    )
    rng = np.random.default_rng(cfg_base.seed)
    print("Generating shared train/test data...", flush=True)
    train = exp.generate_dataset(rng, cfg_base.train_trajectories, cfg_base.trajectory_steps, cfg_base.dt, cfg_base.v_train_amp)
    test = exp.generate_dataset(rng, cfg_base.test_trajectories, cfg_base.trajectory_steps, cfg_base.dt, cfg_base.v_train_amp)
    train_windows = exp.make_windows(train, cfg_base.model_horizon)
    test_windows = exp.make_windows(test, cfg_base.model_horizon)
    case_defs = six.cases(args.case_set)
    plot_case_def = next((case for case in case_defs if case["case"] == args.plot_case), case_defs[0])

    all_metrics: list[dict] = []
    all_pairs: list[dict] = []
    all_pred: list[dict] = []
    figure_rows: list[dict] = []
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
        print(f"Fitting ridge={ridge:g}...", flush=True)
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
                row = six.metric_row(case, model_name, rollout, cfg, CONTROL_MODE)
                row["ridge"] = ridge
                metrics.append(row)
        pairs = six.pair_rows(metrics, rollouts)
        for row in pairs:
            row["ridge"] = ridge
        all_metrics.extend(metrics)
        all_pairs.extend(pairs)
        figure_rows.append({"ridge": ridge, "case": plot_case_def["case"], "figure": plot_case(ridge, plot_case_def, rollouts, fig_dir)})

    closed_summary = summarize_by_ridge(all_pairs)
    final_pred_summary = summarize_prediction_at_final(all_pred, cfg_base.model_horizon)
    write_csv(result_dir / "closed_loop_metrics.csv", all_metrics)
    write_csv(result_dir / "closed_loop_pairwise.csv", all_pairs)
    write_csv(result_dir / "closed_loop_summary_by_ridge.csv", closed_summary)
    write_csv(result_dir / "open_loop_prediction_metrics.csv", all_pred)
    write_csv(result_dir / "open_loop_final_horizon_summary.csv", final_pred_summary)
    write_csv(result_dir / "figures.csv", figure_rows)
    write_report(result_dir, cfg_base, args.ridge_values, closed_summary, final_pred_summary, figure_rows)
    print(f"Wrote results to {result_dir}", flush=True)
    print(f"Wrote figures to {fig_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
