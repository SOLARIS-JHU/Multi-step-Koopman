"""Shared Koopman identification and direct-MPC helpers for paper experiments.

The case studies use different dictionaries and simulators, but they all share
the same algebraic workflow:

* row-vector one-step identification, ``z_next = z @ A + u @ B``;
* condensation of one-step row dynamics into direct horizon matrices ``E, F``;
* causal horizon-wise direct multi-step identification;
* relaxed shifted-refit RLS on a fixed dictionary;
* direct-model open-loop prediction and box-QP MPC utilities.
"""

from __future__ import annotations

import importlib
import math
from typing import Callable

import numpy as np


Array = np.ndarray
RidgeSolver = Callable[[Array, Array, float, tuple[int, ...]], Array]
BlockSolver = Callable[[Array, Array, int, Array], tuple[Array, dict] | Array]


def ridge_solve(
    gram: Array,
    rhs: Array,
    beta: float,
    unpenalized: tuple[int, ...] = (0,),
) -> Array:
    """Solve ridge-regularized normal equations with selected unpenalized rows."""
    reg = beta * np.eye(gram.shape[0], dtype=float)
    for col in unpenalized:
        if col < reg.shape[0]:
            reg[col, col] = 0.0
    lhs = gram + reg
    try:
        return np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        jitter = max(beta, 1e-10)
        return np.linalg.solve(lhs + jitter * np.eye(lhs.shape[0]), rhs)


def unregularized_lstsq_from_gram(gram: Array, rhs: Array, rcond: float = 1e-10) -> Array:
    """Return the minimum-norm no-ridge LS solution from normal-equation stats."""
    return np.linalg.pinv(gram, rcond=rcond) @ rhs


def fit_row_edmdc(
    z0: Array,
    z1: Array,
    u0: Array,
    ridge_beta: float = 0.0,
    ridge_solver: RidgeSolver = ridge_solve,
    unpenalized: tuple[int, ...] = (0,),
    scale_normal_equations: bool = True,
) -> tuple[Array, Array]:
    """Fit row-convention EDMDc: ``z1 = z0 @ A + u0 @ B``."""
    phi = np.hstack([z0, u0])
    scale = 1.0 / phi.shape[0] if scale_normal_equations else 1.0
    gram = scale * (phi.T @ phi)
    rhs = scale * (phi.T @ z1)
    if ridge_beta > 0.0:
        theta = ridge_solver(gram, rhs, ridge_beta, unpenalized)
    else:
        theta = unregularized_lstsq_from_gram(gram, rhs)
    p = z0.shape[1]
    return theta[:p, :], theta[p:, :]


def condense_row_ab_to_direct_prediction(
    a_row: Array,
    b_row: Array,
    decoder: Array,
    horizon: int,
    state_dim: int,
) -> tuple[Array, Array]:
    """Condense row-vector one-step dynamics into direct horizon matrices.

    Inputs use row convention ``z_next = z @ A + u @ B``. The returned matrices
    satisfy ``x_flat = z0 @ E.T + u_flat @ F.T``.
    """
    p = a_row.shape[0]
    control_dim = b_row.shape[0]
    a_col = a_row.T
    b_col = b_row.T
    e = np.zeros((horizon * state_dim, p), dtype=float)
    f = np.zeros((horizon * state_dim, horizon * control_dim), dtype=float)
    a_power = np.eye(p)
    for h in range(horizon):
        a_power = a_col @ a_power
        rows = slice(h * state_dim, (h + 1) * state_dim)
        e[rows, :] = decoder @ a_power
        for j in range(h + 1):
            cols = slice(j * control_dim, (j + 1) * control_dim)
            f[rows, cols] = decoder @ np.linalg.matrix_power(a_col, h - j) @ b_col
    return e, f


def rollout_row_ab_decoded(
    a_row: Array,
    b_row: Array,
    z0: Array,
    u_horizon: Array,
    decoder: Array,
) -> Array:
    """Recursively roll out row-convention one-step dynamics and decode states."""
    n_samples, horizon, _ = u_horizon.shape
    state_dim = decoder.shape[0]
    z = z0.copy()
    pred = np.zeros((n_samples, horizon, state_dim), dtype=float)
    for h in range(horizon):
        z = z @ a_row + u_horizon[:, h, :] @ b_row
        pred[:, h, :] = z @ decoder.T
    return pred


def causal_multistep_from_normal_equations(
    gram: Array,
    rhs: Array,
    horizon: int,
    state_dim: int,
    observable_dim: int,
    control_dim: int,
    solve_block: BlockSolver,
) -> tuple[Array, Array, list[dict]]:
    """Fit direct horizon blocks using only controls up to that horizon."""
    e = np.zeros((horizon * state_dim, observable_dim), dtype=float)
    f = np.zeros((horizon * state_dim, horizon * control_dim), dtype=float)
    info_rows: list[dict] = []
    for h in range(horizon):
        control_cols = observable_dim + np.arange((h + 1) * control_dim)
        cols = np.r_[np.arange(observable_dim), control_cols]
        target_cols = slice(h * state_dim, (h + 1) * state_dim)
        result = solve_block(gram[np.ix_(cols, cols)], rhs[cols, target_cols], h, cols)
        if isinstance(result, tuple):
            theta, info = result
        else:
            theta, info = result, {}
        e[target_cols, :] = theta[:observable_dim, :].T
        f[target_cols, : (h + 1) * control_dim] = theta[observable_dim:, :].T
        info_rows.append(dict(info))
    return e, f, info_rows


def causal_multistep_ridge_from_normal_equations(
    gram: Array,
    rhs: Array,
    horizon: int,
    state_dim: int,
    observable_dim: int,
    control_dim: int,
    ridge_beta: float,
    ridge_solver: RidgeSolver = ridge_solve,
    unpenalized: tuple[int, ...] = (0,),
) -> tuple[Array, Array]:
    """Causal horizon-wise direct multi-step ridge identification."""

    def solve_block(block_gram: Array, block_rhs: Array, _h: int, _cols: Array) -> Array:
        return ridge_solver(block_gram, block_rhs, ridge_beta, unpenalized)

    e, f, _ = causal_multistep_from_normal_equations(
        gram,
        rhs,
        horizon,
        state_dim,
        observable_dim,
        control_dim,
        solve_block,
    )
    return e, f


def direct_predict_flat(e: Array, f: Array, z0: Array, u_flat: Array) -> Array:
    """Predict flattened horizons from a direct model."""
    return z0 @ e.T + u_flat @ f.T


def direct_predict(e: Array, f: Array, z0: Array, u_flat: Array, horizon: int, state_dim: int) -> Array:
    """Predict ``(samples, horizon, state_dim)`` from a direct model."""
    flat = direct_predict_flat(e, f, z0, u_flat)
    return flat.reshape(z0.shape[0], horizon, state_dim)


def paper_rls_normal_equations_from_rollout(
    z0: Array,
    u_horizon: Array,
    true_z_horizon: Array,
    a_row: Array,
    b_row: Array,
) -> tuple[Array, Array]:
    """Accumulate shifted-refit normal equations for the paper-style RLS.

    Shapes:
        z0: ``(N, p)``
        u_horizon: ``(N, H, m)``
        true_z_horizon: ``(N, H, p)``
        a_row: ``(p, p)``
        b_row: ``(m, p)``
    """
    horizon = u_horizon.shape[1]
    if horizon < 2:
        raise ValueError("RLS shifted refit requires horizon >= 2.")
    p = a_row.shape[0]
    control_dim = b_row.shape[0]
    gram = np.zeros((p + control_dim, p + control_dim), dtype=float)
    rhs = np.zeros((p + control_dim, p), dtype=float)
    zhat = z0.copy()
    for h in range(horizon - 1):
        u_shift = u_horizon[:, h + 1, :]
        target = true_z_horizon[:, h + 1, :]
        gram[:p, :p] += zhat.T @ zhat
        gram[:p, p:] += zhat.T @ u_shift
        gram[p:, :p] += u_shift.T @ zhat
        gram[p:, p:] += u_shift.T @ u_shift
        rhs[:p, :] += zhat.T @ target
        rhs[p:, :] += u_shift.T @ target
        zhat = zhat @ a_row + u_horizon[:, h, :] @ b_row
    scale = 1.0 / (z0.shape[0] * (horizon - 1))
    return scale * gram, scale * rhs


def fit_relaxed_shifted_rls(
    z0: Array,
    u_horizon: Array,
    true_z_horizon: Array,
    gamma: float,
    max_iter: int,
    rel_fixed_tol: float,
    ridge_beta: float = 0.0,
    ridge_solver: RidgeSolver = ridge_solve,
    rcond: float = 1e-10,
    progress_callback: Callable[[int, float, float], None] | None = None,
) -> tuple[Array, Array, dict]:
    """Fit fixed-dictionary relaxed shifted-refit RLS in row convention."""
    a_row, b_row = fit_row_edmdc(
        z0,
        true_z_horizon[:, 0, :],
        u_horizon[:, 0, :],
        ridge_beta,
        ridge_solver,
        (0,),
    )
    rel_fixed_history: list[float] = []
    rel_step_history: list[float] = []
    stop_reason = "max_iterations"
    iterations_run = 0
    for iteration in range(1, max_iter + 1):
        gram, rhs = paper_rls_normal_equations_from_rollout(z0, u_horizon, true_z_horizon, a_row, b_row)
        if ridge_beta > 0.0:
            theta_tilde = ridge_solver(gram, rhs, ridge_beta, (0,))
        else:
            theta_tilde = unregularized_lstsq_from_gram(gram, rhs, rcond=rcond)
        p = z0.shape[1]
        a_tilde = theta_tilde[:p, :]
        b_tilde = theta_tilde[p:, :]
        denom = max(float(np.sqrt(np.linalg.norm(a_row) ** 2 + np.linalg.norm(b_row) ** 2)), 1e-12)
        rel_fixed = float(np.sqrt(np.linalg.norm(a_tilde - a_row) ** 2 + np.linalg.norm(b_tilde - b_row) ** 2) / denom)
        rel_step = float(gamma * rel_fixed)
        rel_fixed_history.append(rel_fixed)
        rel_step_history.append(rel_step)
        if progress_callback is not None:
            progress_callback(iteration, rel_fixed, rel_step)
        a_row = (1.0 - gamma) * a_row + gamma * a_tilde
        b_row = (1.0 - gamma) * b_row + gamma * b_tilde
        iterations_run = iteration
        if rel_fixed < rel_fixed_tol:
            stop_reason = f"rel_fixed_below_{rel_fixed_tol:g}"
            break
    meta = {
        "rls_gamma": float(gamma),
        "rls_ridge_beta": float(ridge_beta),
        "rls_max_iter": int(max_iter),
        "rls_iterations_run": int(iterations_run),
        "rls_rel_fixed_tol": float(rel_fixed_tol),
        "rls_stop_reason": stop_reason,
        "rls_rel_fixed_final": rel_fixed_history[-1] if rel_fixed_history else None,
        "rls_rel_step_final": rel_step_history[-1] if rel_step_history else None,
        "rls_rel_fixed_history": rel_fixed_history,
        "rls_rel_step_history": rel_step_history,
        "spectral_radius_A": float(max(abs(np.linalg.eigvals(a_row)))),
    }
    return a_row, b_row, meta


def difference_penalty_matrix(horizon: int, control_dim: int = 1) -> Array:
    """First-difference penalty matrix for flattened horizon controls."""
    if horizon <= 1:
        return np.zeros((0, horizon * control_dim), dtype=float)
    dmat = np.zeros(((horizon - 1) * control_dim, horizon * control_dim), dtype=float)
    for h in range(horizon - 1):
        rows = slice(h * control_dim, (h + 1) * control_dim)
        cols0 = slice(h * control_dim, (h + 1) * control_dim)
        cols1 = slice((h + 1) * control_dim, (h + 2) * control_dim)
        dmat[rows, cols0] = -np.eye(control_dim)
        dmat[rows, cols1] = np.eye(control_dim)
    return dmat


def build_box_qp_matrices(
    f: Array,
    state_weights: Array,
    control_weights: Array | float,
    move_penalty: float = 0.0,
    difference_matrix: Array | None = None,
) -> tuple[Array, float]:
    """Build symmetric QP matrix and projected-gradient step for box MPC."""
    weights = np.asarray(state_weights, dtype=float).reshape(-1)
    if np.isscalar(control_weights):
        control_diag = np.ones(f.shape[1], dtype=float) * float(control_weights)
    else:
        control_diag = np.asarray(control_weights, dtype=float).reshape(-1)
    fw = f * weights[:, None]
    gmat = f.T @ fw + np.diag(control_diag)
    if move_penalty > 0.0:
        if difference_matrix is None:
            raise ValueError("difference_matrix is required when move_penalty > 0.")
        gmat += move_penalty * (difference_matrix.T @ difference_matrix)
    gmat = 0.5 * (gmat + gmat.T)
    lipschitz = 2.0 * max(float(np.linalg.eigvalsh(gmat).max()), 1e-12)
    return gmat, 1.0 / lipschitz


def solve_box_qp_fista(
    gmat: Array,
    hvec: Array,
    step: float,
    bound: float | tuple[float, float],
    warm: Array | None = None,
    max_iter: int = 500,
    tol: float = 1e-7,
) -> Array:
    """Projected FISTA solver for ``u' G u + 2 h' u`` with box constraints."""
    if isinstance(bound, tuple):
        lower, upper = bound
    else:
        lower, upper = -float(bound), float(bound)
    if warm is None:
        uvec = np.zeros_like(hvec)
    else:
        uvec = np.clip(warm.copy(), lower, upper)
    yvec = uvec.copy()
    tval = 1.0
    for _ in range(max_iter):
        grad = 2.0 * (gmat @ yvec + hvec)
        next_u = np.clip(yvec - step * grad, lower, upper)
        if np.linalg.norm(next_u - uvec) <= tol * max(1.0, np.linalg.norm(uvec)):
            return next_u
        next_t = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tval * tval))
        yvec = next_u + ((tval - 1.0) / next_t) * (next_u - uvec)
        uvec = next_u
        tval = next_t
    return uvec


def shifted_warm_start(plan: Array | None, control_dim: int = 1) -> Array | None:
    """Shift a flattened control plan one MPC step forward."""
    if plan is None:
        return None
    if control_dim == 1:
        return np.r_[plan[1:], plan[-1]]
    u_plan = plan.reshape(-1, control_dim)
    return np.vstack([u_plan[1:], u_plan[-1:]]).reshape(-1)


def solve_direct_mpc_cvxpy(
    e: Array,
    f: Array,
    z0: Array,
    x_ref: Array,
    q: Array,
    p_terminal: Array,
    r: float,
    control_dim: int,
    umin: float,
    umax: float,
    cvxpy_module=None,
    solver: str = "OSQP",
) -> Array:
    """Solve Duffing-style direct finite-horizon MPC with CVXPY."""
    cp = cvxpy_module
    if cp is None:
        cp = importlib.import_module("cvxpy")
    horizon = x_ref.size // q.shape[0]
    state_dim = q.shape[0]
    u_var = cp.Variable(horizon * control_dim)
    y_flat = e @ z0 + f @ u_var
    cost = 0
    constraints = [u_var >= umin, u_var <= umax]
    for h in range(horizon):
        rows = slice(h * state_dim, (h + 1) * state_dim)
        cols = slice(h * control_dim, (h + 1) * control_dim)
        qh = p_terminal if h == horizon - 1 else q
        cost += cp.quad_form(y_flat[rows] - x_ref[rows], qh)
        cost += r * cp.sum_squares(u_var[cols])
    problem = cp.Problem(cp.Minimize(cost), constraints)
    problem.solve(solver=getattr(cp, solver), warm_start=True, verbose=False)
    if problem.status not in {"optimal", "optimal_inaccurate"}:
        raise RuntimeError(f"MPC solve failed with status {problem.status}")
    return np.asarray(u_var.value[:control_dim], dtype=float)
