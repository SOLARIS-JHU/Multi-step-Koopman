#!/usr/bin/env python3
"""Write a markdown summary inside the D4 H1 ridge-sweep plot folder."""

from __future__ import annotations

import csv
from pathlib import Path

import run_experiment as exp
import run_phase_lifted_control_experiment as d4


RESULT_DIR = exp.RESULT_DIR / "d4_h1_ridge_sweep" / "H40_R1em2_base"
FIG_DIR = exp.FIG_DIR / "d4_h1_ridge_sweep" / "H40_R1em2_base"
OUT_PATH = FIG_DIR / "EXPERIMENT_SUMMARY.md"
AB_DIR = RESULT_DIR / "one_step_ab_matrices"
RIDGES = [1e-5, 1e-4, 1e-3, 3e-3, 5e-3, 6e-3, 7e-3, 8e-3]


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def as_float(row: dict, key: str) -> float:
    return float(row[key])


def ridge_label(value: float) -> str:
    return f"{value:g}"


def fmt(value: float) -> str:
    return f"{value:.6g}"


def d4_feature_order() -> list[str]:
    phase = []
    for h in range(1, d4.MAX_HARMONIC + 1):
        phase.extend([f"sin{h}", f"cos{h}"])
    names = ["1", *exp.STATE_NAMES, *phase]
    for state_name in exp.STATE_NAMES:
        for phase_name in phase:
            names.append(f"{state_name}*{phase_name}")
    return names


def main() -> int:
    closed = read_csv(RESULT_DIR / "closed_loop_summary_by_ridge.csv")
    open_loop = read_csv(RESULT_DIR / "open_loop_final_horizon_summary.csv")
    figures = read_csv(RESULT_DIR / "figures.csv")
    ab_rows = read_csv(AB_DIR / "a_b_matrix_summary.csv")
    paper_paths = {
        "metadata": RESULT_DIR / "paper_model_metadata.csv",
        "open": RESULT_DIR / "paper_model_open_loop_final_horizon_summary.csv",
        "closed": RESULT_DIR / "paper_model_closed_loop_summary.csv",
        "prune": RESULT_DIR / "paper_model_prune_scan.csv",
        "figures": RESULT_DIR / "paper_model_figures.csv",
    }
    has_paper_comparison = all(path.exists() for path in paper_paths.values())
    if has_paper_comparison:
        paper_meta = read_csv(paper_paths["metadata"])
        paper_open = read_csv(paper_paths["open"])
        paper_closed = read_csv(paper_paths["closed"])
        paper_prune = read_csv(paper_paths["prune"])
        paper_figures = read_csv(paper_paths["figures"])
    closed_by_ridge = {as_float(row, "ridge"): row for row in closed}
    open_by_key = {(as_float(row, "ridge"), row["model"]): row for row in open_loop}
    figure_by_ridge = {as_float(row, "ridge"): row for row in figures}
    ab_by_ridge = {as_float(row, "ridge"): row for row in ab_rows}
    missing = [value for value in RIDGES if value not in closed_by_ridge]
    if missing:
        raise RuntimeError(f"missing ridge values in result CSVs: {missing}")
    missing_ab = [value for value in RIDGES if value not in ab_by_ridge]
    if missing_ab:
        raise RuntimeError(f"missing ridge values in A/B matrix summary: {missing_ab}")

    cfg = exp.Config(
        train_trajectories=900,
        test_trajectories=240,
        trajectory_steps=100,
        model_horizon=40,
        mpc_steps=500,
        v_penalty=1e-2,
        seed=47,
    )
    lines = [
        "# D4 H1 Ridge Sweep Summary",
        "",
        "This folder contains transparent-overlay rollout plots for the D4 H1-control ridge sweep.",
        "",
        "## Experiment Parameters",
        "",
        "| parameter | value |",
        "|---|---|",
        "| system | `y''' + 3 y'' + 2 y' + (6 + sin(5t)) y = 5 u' + (5 + 2 cos(2.5t)) u` |",
        "| state | `x = [y, ydot, yddot, u]` |",
        "| phase | `theta = 2.5 t` |",
        "| target | `y = 1`, with state target `[1, 0, 0, 0]` in the D4 MPC cost |",
        "| dictionary | D4 Fourier-state closure |",
        "| observable dimension | `45` |",
        "| observables | ordered as `[1, x, phase, y*phase, ydot*phase, yddot*phase, u*phase]` |",
        "| phase block | `[sin(theta), cos(theta), sin(2theta), cos(2theta), sin(3theta), cos(3theta), sin(4theta), cos(4theta)]` |",
        "| control lift | `[v, v*sin(theta), v*cos(theta)]` |",
        "| control dimension per step | `3` |",
        "| learned models | one-step ridge and direct multi-step ridge |",
        f"| ridge values | `{', '.join(ridge_label(value) for value in RIDGES)}` |",
        f"| dt | `{cfg.dt:g}` |",
        f"| model/MPC horizon | `{cfg.model_horizon}` |",
        f"| MPC rollout steps | `{cfg.mpc_steps}` |",
        f"| control penalty R on v | `{cfg.v_penalty:g}` |",
        f"| move penalty | `{cfg.move_penalty:g}` |",
        f"| v bound | `{cfg.v_bound:g}` |",
        f"| training trajectories | `{cfg.train_trajectories}` |",
        f"| held-out test trajectories | `{cfg.test_trajectories}` |",
        f"| trajectory steps | `{cfg.trajectory_steps}` |",
        f"| trajectory buffer | `60` |",
        f"| training control amplitude | `{cfg.v_train_amp:g}` |",
        f"| random seed | `{cfg.seed}` |",
        "| closed-loop cases | base six cases: `far_below_rest`, `far_below_wrong_u`, `below_falling_wrong_u` at phase indices 2 and 6 |",
        "| plotted case | `far_below_rest_phase2` |",
        "| plot alpha | `0.6` for both model curves |",
        "",
        "## Exact D4 Fourier Closure",
        "",
        "Let `phase(theta)` be",
        "",
        "```text",
        "[sin(theta), cos(theta), sin(2theta), cos(2theta), sin(3theta), cos(3theta), sin(4theta), cos(4theta)]",
        "```",
        "",
        "For state `x = [y, ydot, yddot, u]`, the D4 observable map is",
        "",
        "```text",
        "phi_D4(x, theta) = [1, y, ydot, yddot, u, phase(theta),",
        "                    y * phase(theta),",
        "                    ydot * phase(theta),",
        "                    yddot * phase(theta),",
        "                    u * phase(theta)]",
        "```",
        "",
        "The resulting feature order is:",
        "",
        "```text",
        ", ".join(d4_feature_order()),
        "```",
        "",
        "## Training Data Generation",
        "",
        "Training and held-out open-loop test data are generated by simulating the true nonlinear/time-varying ODE with random initial conditions and random held controls.",
        "",
        "| component | details |",
        "|---|---|",
        "| number of training trajectories | `900` |",
        "| number of held-out test trajectories | `240` |",
        "| trajectory length | `100` control steps, because `horizon 40 + trajectory buffer 60` |",
        "| integration step | `dt = 0.02` with RK4 |",
        "| initial `y` | uniform on `[-1.2, 1.2]` |",
        "| initial `ydot` | uniform on `[-0.8, 0.8]` |",
        "| initial `yddot` | uniform on `[-0.8, 0.8]` |",
        "| initial `u` | uniform on `[-0.4, 0.4]` |",
        "| initial phase `theta` | uniform on `[0, 2*pi]` |",
        "| training control `v` | held piecewise-constant random sequence with values uniform on `[-1.5, 1.5]` |",
        "| hold duration | each held segment lasts an integer number of steps sampled uniformly from `2..9` |",
        "| random seed | `47`; the test dataset is generated after the training dataset using the same RNG stream |",
        "",
        "Windowing for model fitting uses every causal start index from each trajectory. For each start, the regressor contains the D4 observables at the current state/phase and the future lifted control sequence over the prediction horizon. The one-step model fits the next D4 observable and then rolls out powers of the learned `A`; the direct multi-step model fits each future horizon map directly with only the causal controls `v_0, ..., v_k` available at horizon step `k`.",
        "",
        "## Closed-Loop Results",
        "",
        "| ridge | wins | one-step RMSE | multi-step RMSE | delta multi-one | one final | multi final | y disagreement | v RMSE |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ridge in RIDGES:
        row = closed_by_ridge[ridge]
        lines.append(
            f"| {ridge_label(ridge)} | {row['multi_step_ridge_wins_rms']}/{row['cases']} | "
            f"{fmt(float(row['mean_one_step_rms_y_error']))} | "
            f"{fmt(float(row['mean_multi_step_ridge_rms_y_error']))} | "
            f"{fmt(float(row['mean_delta_rms_y_error_multi_minus_one']))} | "
            f"{fmt(float(row['mean_one_step_final_abs_y_error']))} | "
            f"{fmt(float(row['mean_multi_step_ridge_final_abs_y_error']))} | "
            f"{fmt(float(row['mean_y_trajectory_rmse_between_models']))} | "
            f"{fmt(float(row['mean_v_trajectory_rmse']))} |"
        )
    lines.extend(
        [
            "",
            "## Open-Loop Results At H=40",
            "",
            "| ridge | one-step y RMSE | multi-step y RMSE | one-step state RMSE | multi-step state RMSE | one-step u RMSE | multi-step u RMSE |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for ridge in RIDGES:
        one = open_by_key[(ridge, "one-step")]
        multi = open_by_key[(ridge, "multi-step ridge")]
        lines.append(
            f"| {ridge_label(ridge)} | {fmt(float(one['y_rmse']))} | {fmt(float(multi['y_rmse']))} | "
            f"{fmt(float(one['state_rmse']))} | {fmt(float(multi['state_rmse']))} | "
            f"{fmt(float(one['u_rmse']))} | {fmt(float(multi['u_rmse']))} |"
        )
    if has_paper_comparison:
        selected_prune = [row for row in paper_prune if int(float(row["acceptable"])) == 1]
        selected_prune.sort(key=lambda row: (int(row["pruned_observables"]), float(row["threshold"])), reverse=True)
        best_prune = selected_prune[0]
        paper_fig = Path(paper_figures[0]["figure"])
        lines.extend(
            [
                "",
                "## Paper Model Comparison At Ridge 0.005",
                "",
                "This focused comparison uses the same D4 H1 dictionary, horizon, MPC loss, box constraint, data-generation settings, and six closed-loop cases as the ridge sweep, but adds the two paper-facing baselines used in the other case studies: fixed-dictionary RLS and pruned multi-step MPC.",
                "",
                "The RLS baseline is a no-ridge, fixed-dictionary, relaxed shifted-refit model with `gamma = 0.005` and 20 relaxed iterations. The pruned model is selected by scanning thresholds and requiring that at least one observable be removed while the held-out H=40 y-RMSE increases by at most 5% and at most `5e-4` in absolute value.",
                "",
                "### Model Dimensions",
                "",
                "| model | observables kept | full observables | pruned | control dim | notes |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for row in paper_meta:
            notes = ""
            if row["model"] == "RLS":
                notes = f"gamma={row['rls_gamma']}, iters={row['rls_iterations_run']}, rho(A)={fmt(float(row['spectral_radius_A']))}"
            elif row["model"] == "pruned multi-step ridge":
                notes = f"threshold={fmt(float(row['prune_threshold']))}"
            lines.append(
                f"| {row['model']} | {row['kept_observables']} | {row['full_observable_dim']} | "
                f"{row['pruned_observables']} | {row['control_dim']} | {notes} |"
            )
        lines.extend(
            [
                "",
                "### Held-Out Open-Loop Prediction At H=40",
                "",
                "| model | y RMSE | state RMSE | u RMSE |",
                "|---|---:|---:|---:|",
            ]
        )
        for row in paper_open:
            lines.append(
                f"| {row['model']} | {fmt(float(row['y_rmse']))} | "
                f"{fmt(float(row['state_rmse']))} | {fmt(float(row['u_rmse']))} |"
            )
        lines.extend(
            [
                "",
                "### Closed-Loop Six-Case Summary",
                "",
                "| model | cases | mean RMS y error | median RMS y error | mean final abs y error | mean abs v | max abs v |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in paper_closed:
            lines.append(
                f"| {row['model']} | {row['cases']} | {fmt(float(row['mean_rms_y_error']))} | "
                f"{fmt(float(row['median_rms_y_error']))} | {fmt(float(row['mean_final_abs_y_error']))} | "
                f"{fmt(float(row['mean_abs_v']))} | {fmt(float(row['max_abs_v']))} |"
            )
        lines.extend(
            [
                "",
                "### Pruning Selection",
                "",
                f"The selected threshold `{fmt(float(best_prune['threshold']))}` keeps `{best_prune['kept_observables']}` of `45` observables and prunes `{best_prune['pruned_observables']}`. The H=40 y-RMSE changes from `{fmt(float(best_prune['base_horizon_y_rmse']))}` to `{fmt(float(best_prune['pruned_horizon_y_rmse']))}`, a relative increase of `{fmt(100.0 * float(best_prune['relative_increase']))}%`.",
                "",
                "| threshold | kept | pruned | H=40 y RMSE | relative increase | acceptable |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in paper_prune:
            lines.append(
                f"| {fmt(float(row['threshold']))} | {row['kept_observables']} | {row['pruned_observables']} | "
                f"{fmt(float(row['pruned_horizon_y_rmse']))} | {fmt(100.0 * float(row['relative_increase']))}% | "
                f"{row['acceptable']} |"
            )
        lines.extend(
            [
                "",
                "### Paper Comparison Plot",
                "",
                f"| case | plot |",
                f"|---|---|",
                f"| {paper_figures[0]['case']} | [{paper_fig.name}]({paper_fig.name}) |",
            ]
        )
    lines.extend(
        [
            "",
            "## One-Step A Matrix Diagnostics",
            "",
            "These diagnostics are for the one-step ridge model only. `||A||2` is the spectral/operator 2-norm, and `rho(A)` is the spectral radius.",
            "",
            "| ridge | A shape | B shape | ||A||2 | rho(A) | max abs A | ||B||2 | max abs B |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for ridge in RIDGES:
        row = ab_by_ridge[ridge]
        lines.append(
            f"| {ridge_label(ridge)} | {row['a_shape']} | {row['b_shape']} | "
            f"{fmt(float(row['a_operator_norm_2']))} | {fmt(float(row['a_spectral_radius']))} | "
            f"{fmt(float(row['a_max_abs_entry']))} | {fmt(float(row['b_operator_norm_2']))} | "
            f"{fmt(float(row['b_max_abs_entry']))} |"
        )
    lines.extend(
        [
            "",
            "## Plots",
            "",
            "| ridge | plot |",
            "|---:|---|",
        ]
    )
    for ridge in RIDGES:
        figure_path = Path(figure_by_ridge[ridge]["figure"])
        lines.append(f"| {ridge_label(ridge)} | [{figure_path.name}]({figure_path.name}) |")
    lines.extend(
        [
            "",
            "## Source Tables",
            "",
            f"- Results folder: `{RESULT_DIR.relative_to(exp.EXP_DIR).as_posix()}`",
            "- `closed_loop_summary_by_ridge.csv`",
            "- `open_loop_final_horizon_summary.csv`",
            "- `closed_loop_metrics.csv`",
            "- `closed_loop_pairwise.csv`",
            "- `figures.csv`",
            "- `paper_model_closed_loop_metrics.csv`",
            "- `paper_model_closed_loop_summary.csv`",
            "- `paper_model_open_loop_prediction_metrics.csv`",
            "- `paper_model_open_loop_final_horizon_summary.csv`",
            "- `paper_model_metadata.csv`",
            "- `paper_model_prune_scan.csv`",
            "- `paper_model_figures.csv`",
            "",
            "## Source Python Files",
            "",
            "| file | role |",
            "|---|---|",
            "| `run_experiment.py` | Defines the ODE/RK4 simulator, dataset generation, ridge solver, QP solver, and shared experiment configuration defaults. |",
            "| `run_phase_lifted_control_experiment.py` | Implements the D4 Fourier-state closure, phase-lifted control features, one-step ridge fit, direct multi-step ridge fit, prediction, and D4 MPC rollout. |",
            "| `run_d4_cos1_control_six_cases.py` | Provides the six closed-loop initial conditions and shared metric/pairwise summary helpers reused by this H1 sweep. |",
            "| `run_d4_h1_ridge_sweep.py` | Runs the main D4 H1 ridge sweep for `[v, v*sin(theta), v*cos(theta)]`, producing closed-loop/open-loop CSVs and one plot per ridge. |",
            "| `run_d4_h1_paper_model_comparison.py` | Adds the paper-facing RLS and pruned multi-step comparison at the representative ridge value, including pruning-threshold selection and six-case closed-loop rollouts. |",
            "| `add_d4_h1_ridge_values.py` | Adds selected ridge values to an existing H1 sweep without rerunning completed ridge cases, merging CSVs and generating plots. |",
            "| `analyze_d4_h1_ab_matrices.py` | Regenerates one-step D4 H1 `A`/`B` matrices for selected ridge values and computes `||A||2`, `rho(A)`, and related matrix norms. |",
            "| `write_d4_h1_plot_folder_summary.py` | Generates this markdown summary from the saved CSVs, matrix diagnostics, and figure index. |",
        ]
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
