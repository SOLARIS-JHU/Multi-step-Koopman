"""Shared, self-contained helpers for the d4 H1 experiments.

These functions depend only on ``numpy`` and ``run_experiment``.
"""

from __future__ import annotations

import numpy as np

import run_experiment as exp


def phase_value(phase_index: int, phase_count: int = 8) -> float:
    return float(2.0 * np.pi * phase_index / phase_count)

# Initial conditions we use to generate the closed-loop MPC rollouts. Each case is a dict with keys:
# - family: a string describing the case family (e.g., "far_below_rest")
# - case: a string describing the specific case (e.g., "far_below_rest_phase2")
# - x0: a numpy array of shape (4,) representing the initial state
# - rationale: a string describing the rationale for the case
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


def safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text)
