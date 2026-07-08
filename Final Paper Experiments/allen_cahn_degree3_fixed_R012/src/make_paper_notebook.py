#!/usr/bin/env python3
"""Generate a self-contained fixed-R Allen-Cahn paper notebook."""

from __future__ import annotations

import json
from pathlib import Path


EXP_DIR = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = EXP_DIR / "notebooks" / "allen_cahn_narrow_long_horizon_m6_fixed_R012.ipynb"


cells: list[dict] = []


def as_notebook_source(source: str) -> list[str]:
    return source.splitlines(keepends=True)


def markdown(source: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": as_notebook_source(source.strip() + "\n")})


def code(source: str) -> None:
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": as_notebook_source(source.strip("\n") + "\n"),
        }
    )


markdown(
    r"""
# Allen-Cahn fixed-$R$ comparison: Koopman MPC vs true-model NMPC

This notebook is the reproducible, paper-facing version of the six-actuator
narrow/long-horizon Allen-Cahn experiment. It uses the current experiment setup
with

- six narrow Gaussian actuators,
- training horizon 30,
- MPC/model horizon 20,
- direct multi-step windows matched against one-step windows from the same
  starting indices, and
- fixed MPC control penalty `R_SCALE = 0.12`.

The notebook intentionally suppresses the hyperparameter sweep. It loads cached
`E,F` matrices when available, identifies the one-step and ridge multi-step
models only when refitting is requested, loads the cached elastic-net
`tau=1e-1`, `beta=1e-4` multi-step model, constructs a threshold-`0.1` pruned
elastic-net variant, runs closed-loop MPC from the small tracked
`x0_index=0` evaluation file, and writes the RMS error, control magnitude,
state/error heatmap, and control heatmap figures. The full training dataset is
needed only if `REFIT_MODELS = True` or a required cache is missing.

## Controlled Allen-Cahn equation

We consider the one-dimensional controlled Allen-Cahn PDE on the periodic domain
$x \in [0,1)$:

$$
\partial_t y(x,t)
= \epsilon^2 \partial_{xx} y(x,t) + y(x,t) - y(x,t)^3
  + \sum_{j=0}^{m-1} b_j(x) u_j(t),
$$

with $\epsilon = 0.04$ and $m = 6$ control channels. The target state in the
closed-loop runs is the stable uniform state $y_\star(x) \equiv 1$.

The actuators are narrow periodic Gaussian profiles. Their centers are evenly
spaced at

$$
c_j = j / 6, \qquad j = 0,\ldots,5,
$$

and the profile width is `ACTUATOR_WIDTH = 0.04`. Each profile is normalized in
Euclidean norm on the spatial grid. With periodic distance
$d_{\mathbb{T}}(x,c_j) = \min(|x-c_j|, 1-|x-c_j|)$, the discrete actuator shape is

$$
b_j(x_i) \propto
\exp\left(-\frac{1}{2}\left(\frac{d_{\mathbb{T}}(x_i,c_j)}{0.04}\right)^2\right).
$$

The MPC inputs satisfy the box constraint $|u_j(t)| \le 0.25$. By default, the
closed-loop plots show an uncontrolled zero-input baseline, the condensed
single-step MPC, the elastic-net MPC, the pruned elastic-net MPC, and a
true-model NMPC baseline. The ridge multi-step MPC remains loaded for reference
and can be restored through
`MPC_MODEL_TO_PLOT = "ridge"`.
"""
)


code(
    r"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

try:
    import pandas as pd
except ImportError:  # pandas is convenient for display, but not required.
    pd = None


def find_repo_root(start: Path) -> Path:
    for candidate in [start.resolve(), *start.resolve().parents]:
        if (candidate / "generate_allen_cahn_dataset.py").exists():
            return candidate
        if (candidate / "Final Paper Experiments").exists() and (candidate / ".git").exists():
            return candidate
        if (candidate / "reproduce.py").exists() and (candidate / "allen_cahn_degree3_fixed_R012").exists():
            return candidate
    raise RuntimeError("Could not locate repository root from the current working directory.")


REPO_ROOT = find_repo_root(Path.cwd())


def find_experiment_dir(start: Path) -> Path:
    for candidate in [start.resolve(), *start.resolve().parents]:
        if candidate.name == "allen_cahn_degree3_fixed_R012":
            return candidate
        nested = candidate / "allen_cahn_degree3_fixed_R012"
        if nested.exists():
            return nested
        legacy = candidate / "experiments" / "final_paper_experiments" / "allen_cahn_degree3_fixed_R012"
        if legacy.exists():
            return legacy
    return REPO_ROOT / "allen_cahn" / "experiments" / "allen_cahn_narrow_long_horizon_m6"


EXP_DIR = find_experiment_dir(Path.cwd())
DATA_DIR = EXP_DIR / "data"
RESULT_DIR = EXP_DIR / "results"
FIG_DIR = EXP_DIR / "figures"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = DATA_DIR / "allen_cahn_narrow_w004_h30_m6_train.npz"
EVAL_X0_PATH = DATA_DIR / "allen_cahn_narrow_w004_h30_m6_eval_x0_index0.npz"
MODEL_CACHE = RESULT_DIR / "narrow_w004_h20_m6_ridge0p01_sliding_ms_matched_1s_models.npz"
ELASTIC_NET_MODEL_CACHE = RESULT_DIR / "narrow_w004_h20_m6_causal_en_tau0p1_beta0p0001_sliding_ms_matched_1s_models.npz"
RLS_MODEL_CACHE = RESULT_DIR / "narrow_w004_h20_m6_paper_rls_no_ridge_sliding_ms_matched_1s_models.npz"
LEGACY_EVAL_PATH = REPO_ROOT / "allen_cahn_multistep.npz"

# Paper-facing controls. The comparison is fixed at R=0.12, with no sweep.
REGENERATE_DATA = False
REFIT_MODELS = False
X0_INDEX = 0
R_SCALE = 0.12
CLOSED_LOOP_STEPS = 603
MPC_MODEL_TO_PLOT = "elastic-net"  # "elastic-net" or "ridge"
PRUNED_ELASTIC_NET_THRESHOLD = 0.1

# Sayed-Lucia fixed-dictionary RLS Koopman baseline. The Allen-Cahn dictionary
# is much wider than the time-varying toy example, so this paper-style shifted
# refit uses a deterministic subset of matched training windows by default.
RLS_GAMMA = 0.005
RLS_NUM_ITERS = 20
RLS_REL_FIXED_TOL = 1e-3
RLS_MAX_WINDOWS = 1000  # Set to None to use every matched training window.

# Current experiment setup.
NX = 64
N_CONTROLS = 6
TRAIN_HORIZON = 30
MODEL_HORIZON = 20
RIDGE = 1e-2
ELASTIC_NET_TAU = 1e-1
ELASTIC_NET_BETA = 1e-4
DT = 0.015
EPSILON = 0.04
CONTROL_BOUND = 0.25
INPUT_AMP = 0.25
ACTUATOR_WIDTH = 0.04
MIN_HOLD = 2
MAX_HOLD = 12
N_TRAJECTORIES = 20_000
SEED = 11

PG_MAX_ITER = 1200
PG_TOL = 1e-7
MOVE_SCALE = 0.0
TARGET_VALUE = 1.0
FIG_PREFIX = f"narrow_w004_h20_m6_fixed_R0p12_x0_{X0_INDEX}"

# True-model NMPC baseline. This is a local numerical nonlinear program solve
# over the same horizon, loss, and box constraints as the learned MPCs.
RUN_NMPC_BASELINE = True
NMPC_MAX_ITER = 80
NMPC_FTOL = 1e-9
NMPC_GTOL = 1e-6
NMPC_MAX_LINESEARCH = 25

print("Repository root:", REPO_ROOT)
print("Experiment directory:", EXP_DIR)
print("Training data:", DATA_PATH)
print("Evaluation x0 data:", EVAL_X0_PATH)
print("Ridge model cache:", MODEL_CACHE)
print("Elastic-net model cache:", ELASTIC_NET_MODEL_CACHE)
print("RLS model cache:", RLS_MODEL_CACHE)
print("MPC model plotted:", MPC_MODEL_TO_PLOT)
print("Pruned elastic-net threshold:", PRUNED_ELASTIC_NET_THRESHOLD)
print("RLS max windows:", RLS_MAX_WINDOWS)
print("Run true-model NMPC baseline:", RUN_NMPC_BASELINE)
"""
)


markdown(
    r"""
## Numerical utilities

The cells below keep the notebook self-contained: the Allen-Cahn integrator,
training-data generator, EDMDc identification routines, MPC solver, and plotting
utilities are all defined here. Paths are still relative to the experiment
folder so the generated data, models, and figures land beside the rest of the
current experiment outputs.

The PDE is discretized on `NX = 64` equally spaced periodic grid points. The
second derivative is approximated with the standard centered periodic
finite-difference Laplacian,

$$
(\partial_{xx} y)(x_i) \approx
\frac{y_{i-1} - 2y_i + y_{i+1}}{\Delta x^2},
$$

where indices wrap around the domain. Time integration uses a classical
fourth-order Runge-Kutta step with `DT = 0.015`. Training trajectories are
generated from smooth random periodic initial conditions and piecewise-constant
pseudo-random binary controls with amplitude `INPUT_AMP = 0.25`; each control
channel holds its sign for a random duration between `MIN_HOLD = 2` and
`MAX_HOLD = 12` time steps.
"""
)


code(
    r"""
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
"""
)


code(
    r"""
def generate_training_data(path: Path) -> None:
    rng = np.random.default_rng(SEED)
    grid = np.linspace(0.0, 1.0, NX, endpoint=False)
    lap = periodic_laplacian_matrix(NX, 1.0 / NX)
    actuators, actuator_centers = gaussian_actuator_profiles(
        grid,
        N_CONTROLS,
        ACTUATOR_WIDTH,
    )

    x_data = np.zeros((N_TRAJECTORIES, NX, TRAIN_HORIZON), dtype=float)
    y_data = np.zeros_like(x_data)
    u_data = np.zeros((N_TRAJECTORIES, N_CONTROLS, TRAIN_HORIZON), dtype=float)

    start = time.perf_counter()
    for traj in range(N_TRAJECTORIES):
        state = random_initial_condition(grid, rng)
        u_seq = make_prbs_controls(
            TRAIN_HORIZON,
            N_CONTROLS,
            INPUT_AMP,
            rng,
            MIN_HOLD,
            MAX_HOLD,
        )
        for k in range(TRAIN_HORIZON):
            x_data[traj, :, k] = state
            u_data[traj, :, k] = u_seq[:, k]
            state = rk4_step(state, u_seq[:, k], DT, lap, actuators, EPSILON)
            y_data[traj, :, k] = state

        if (traj + 1) % 500 == 0:
            elapsed = time.perf_counter() - start
            print(f"generated {traj + 1}/{N_TRAJECTORIES} trajectories in {elapsed:.1f}s")

    np.savez_compressed(
        path,
        X=x_data,
        Y=y_data,
        U=u_data,
        grid=grid,
        actuators=actuators,
        actuator_centers=actuator_centers,
        dt=DT,
        epsilon=EPSILON,
        nx=NX,
        horizon=TRAIN_HORIZON,
        n_controls=N_CONTROLS,
        input_amp=INPUT_AMP,
        min_hold=MIN_HOLD,
        max_hold=MAX_HOLD,
        actuator_width=ACTUATOR_WIDTH,
        initial_noise=0.0,
        seed=SEED,
    )
    print(f"Saved {path}")
    print(f"X={x_data.shape}, Y={y_data.shape}, U={u_data.shape}")


NEED_TRAINING_DATA = (
    REGENERATE_DATA
    or REFIT_MODELS
    or not MODEL_CACHE.exists()
    or not RLS_MODEL_CACHE.exists()
)
if REGENERATE_DATA or (NEED_TRAINING_DATA and not DATA_PATH.exists()):
    generate_training_data(DATA_PATH)
elif DATA_PATH.exists():
    print(f"Using cached training data: {DATA_PATH}")
else:
    print(
        "Training data is not present. Cached model plots can still run; "
        "set REGENERATE_DATA=True or provide DATA_PATH before refitting."
    )
"""
)


markdown(
    r"""
## Load data and identify one-step / direct multi-step models

Both models use the same regression-row starts: each trajectory contributes
`TRAIN_HORIZON - MODEL_HORIZON + 1` windows. The one-step model maps
`(x_t, u_t)` to `psi(x_{t+1})` from those same starts and is condensed over the
MPC horizon. The direct multi-step model is fit horizon-by-horizon: horizon
block `k` maps `(x_t, u_t, ..., u_{t+k})` to `x_{t+k+1}`, which enforces the
same causal lower-triangular control structure used by the Duffing and
time-varying-system experiments.

The ridge fits solve normal equations with a shared Gram matrix. For a feature
matrix $\Phi$ and target matrix $Y$, the ridge estimate is

$$
\Theta_{\rm ridge}
= \arg\min_{\Theta} \|\Phi\Theta - Y\|_F^2
  + \beta \|\Theta_{\mathcal P}\|_F^2,
$$

where the constant observable column is left unpenalized and
`RIDGE = 1e-2`. The single-step ridge model is first fit in lifted coordinates
and then condensed over `MODEL_HORIZON = 20`; the direct multi-step ridge model
uses one shared Gram matrix, then solves one prefix-control regression per
horizon block.

The elastic-net multi-step model is loaded from the cached causal fit with
`ELASTIC_NET_TAU = 1e-1` and `ELASTIC_NET_BETA = 1e-4`. For each horizon block
`k`, it uses only controls `u_t, ..., u_{t+k}` and solves

$$
\Theta_{\rm en}^{(k)}
= \arg\min_{\Theta} \|\Phi_k\Theta - Y_k\|_F^2
  + \beta \|\Theta_{\mathcal P}\|_F^2
  + \tau \|\Theta_{\mathcal E}\|_1,
$$

where the L1 penalty is applied to observable columns in `E`, not to `F`.

The pruned elastic-net variant uses the same `F` matrix and zeros observable
columns of `E` whose column infinity norm is below
`PRUNED_ELASTIC_NET_THRESHOLD = 0.1`. For the cached `tau=1e-1`,
`beta=1e-4` model, this reduces the active observable count from `193` to
`127` (`66` columns pruned).
"""
)


code(
    r"""
if DATA_PATH.exists():
    with np.load(DATA_PATH, allow_pickle=True) as data:
        X_TRAIN = data["X"]
        Y_TRAIN = data["Y"]
        U_TRAIN = data["U"]
        GRID = data["grid"]
        ACTUATORS = data["actuators"]
        ACTUATOR_CENTERS = data["actuator_centers"]
        DATA_DT = float(data["dt"])

    if X_TRAIN.shape[1] != NX:
        raise ValueError(f"Expected nx={NX}, got {X_TRAIN.shape[1]}")
    if U_TRAIN.shape[1] != N_CONTROLS:
        raise ValueError(f"Expected {N_CONTROLS} controls, got {U_TRAIN.shape[1]}")
    if not np.isclose(DATA_DT, DT):
        raise ValueError(f"Expected dt={DT}, got {DATA_DT}")

    print("X_TRAIN", X_TRAIN.shape)
    print("Y_TRAIN", Y_TRAIN.shape)
    print("U_TRAIN", U_TRAIN.shape)
else:
    X_TRAIN = None
    Y_TRAIN = None
    U_TRAIN = None
    GRID = np.linspace(0.0, 1.0, NX, endpoint=False)
    ACTUATORS, ACTUATOR_CENTERS = gaussian_actuator_profiles(
        GRID,
        N_CONTROLS,
        ACTUATOR_WIDTH,
    )
    DATA_DT = DT
    print("Training data not loaded; using deterministic grid and actuator profiles for cached-model plots.")
"""
)


code(
    r"""
def psi_x(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return np.hstack([np.ones((arr.shape[0], 1)), arr, arr**2, arr**3])


def stack_controls(u_arr: np.ndarray, horizon: int) -> np.ndarray:
    return np.transpose(u_arr[:, :, :horizon], (0, 2, 1)).reshape(
        u_arr.shape[0],
        horizon * u_arr.shape[1],
    )


def solve_from_normal_equations(
    gram: np.ndarray,
    rhs: np.ndarray,
    beta: float,
    unpenalized_columns: tuple[int, ...] = (0,),
) -> np.ndarray:
    reg = np.eye(gram.shape[0]) * beta
    for col in unpenalized_columns:
        if col < reg.shape[0]:
            reg[col, col] = 0.0
    return np.linalg.solve(gram + reg, rhs)


def observable_dimension() -> int:
    return 1 + 3 * NX


def state_projection_matrix() -> np.ndarray:
    p = observable_dimension()
    cx = np.zeros((NX, p), dtype=float)
    cx[:, 1 : 1 + NX] = np.eye(NX)
    return cx
"""
)


code(
    r"""
def compute_multistep_normal_equations(
    x_train: np.ndarray,
    y_train: np.ndarray,
    u_train: np.ndarray,
    horizon: int,
    p: int,
    chunk_size: int = 5000,
) -> tuple[np.ndarray, np.ndarray]:
    n_features = p + horizon * N_CONTROLS
    n_targets = horizon * NX
    gram = np.zeros((n_features, n_features), dtype=float)
    rhs = np.zeros((n_features, n_targets), dtype=float)
    window_starts = range(x_train.shape[2] - horizon + 1)

    for window_start in window_starts:
        window_stop = window_start + horizon
        for start in range(0, x_train.shape[0], chunk_size):
            stop = min(start + chunk_size, x_train.shape[0])
            z0 = psi_x(x_train[start:stop, :, window_start])
            u_full = stack_controls(u_train[start:stop, :, window_start:window_stop], horizon)
            features = np.hstack([z0, u_full])
            targets = np.transpose(
                y_train[start:stop, :, window_start:window_stop],
                (0, 2, 1),
            ).reshape(stop - start, n_targets)
            gram += features.T @ features
            rhs += features.T @ targets
    return gram, rhs


def compute_one_step_normal_equations(
    x_train: np.ndarray,
    y_train: np.ndarray,
    u_train: np.ndarray,
    p: int,
    chunk_size: int = 5000,
) -> tuple[np.ndarray, np.ndarray]:
    n_features = p + N_CONTROLS
    gram = np.zeros((n_features, n_features), dtype=float)
    rhs = np.zeros((n_features, p), dtype=float)
    step_indices = range(x_train.shape[2] - MODEL_HORIZON + 1)

    for k in step_indices:
        for start in range(0, x_train.shape[0], chunk_size):
            stop = min(start + chunk_size, x_train.shape[0])
            z = psi_x(x_train[start:stop, :, k])
            z_next = psi_x(y_train[start:stop, :, k])
            features = np.hstack([z, u_train[start:stop, :, k]])
            gram += features.T @ features
            rhs += features.T @ z_next
    return gram, rhs


def construct_one_step_condensed(
    a_matrix: np.ndarray,
    b_matrix: np.ndarray,
    horizon: int,
    cx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    powers = [np.eye(a_matrix.shape[0])]
    for _ in range(horizon):
        powers.append(powers[-1] @ a_matrix.T)

    e_os = np.vstack([cx @ powers[k + 1] for k in range(horizon)])
    f_os = np.zeros((horizon * NX, horizon * N_CONTROLS), dtype=float)
    for k in range(horizon):
        for j in range(k + 1):
            rows = slice(k * NX, (k + 1) * NX)
            cols = slice(j * N_CONTROLS, (j + 1) * N_CONTROLS)
            f_os[rows, cols] = cx @ powers[k - j] @ b_matrix.T
    return e_os, f_os


def unregularized_lstsq_from_gram(gram: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    # Return the minimum-norm no-ridge LS solution from normal-equation stats.
    return np.linalg.pinv(gram) @ rhs


def rls_window_pairs(max_windows) -> tuple[np.ndarray, np.ndarray]:
    if X_TRAIN is None or Y_TRAIN is None or U_TRAIN is None:
        raise FileNotFoundError(f"Training data is required to fit RLS: {DATA_PATH}")
    n_starts = TRAIN_HORIZON - MODEL_HORIZON + 1
    total = X_TRAIN.shape[0] * n_starts
    if max_windows is None or total <= max_windows:
        flat = np.arange(total, dtype=int)
    else:
        flat = np.linspace(0, total - 1, int(max_windows), dtype=int)
    traj_idx = flat // n_starts
    start_idx = flat % n_starts
    return traj_idx, start_idx


def rls_training_arrays(max_windows) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    traj_idx, start_idx = rls_window_pairs(max_windows)
    n = traj_idx.size
    p = observable_dimension()
    z0 = np.zeros((n, p), dtype=float)
    true_z = np.zeros((n, MODEL_HORIZON, p), dtype=float)
    u_horizon = np.zeros((n, MODEL_HORIZON, N_CONTROLS), dtype=float)

    x0_rows = np.stack(
        [X_TRAIN[traj, :, start] for traj, start in zip(traj_idx, start_idx)],
        axis=0,
    )
    z0[:] = psi_x(x0_rows)
    for h in range(MODEL_HORIZON):
        future_rows = np.stack(
            [Y_TRAIN[traj, :, start + h] for traj, start in zip(traj_idx, start_idx)],
            axis=0,
        )
        true_z[:, h, :] = psi_x(future_rows)
        u_horizon[:, h, :] = np.stack(
            [U_TRAIN[traj, :, start + h] for traj, start in zip(traj_idx, start_idx)],
            axis=0,
        )
    return z0, u_horizon, true_z


def initial_rls_one_step_ab(
    z0: np.ndarray,
    u_horizon: np.ndarray,
    true_z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    phi = np.hstack([z0, u_horizon[:, 0, :]])
    rhs_target = true_z[:, 0, :]
    scale = 1.0 / phi.shape[0]
    theta = unregularized_lstsq_from_gram(scale * (phi.T @ phi), scale * (phi.T @ rhs_target))
    p = z0.shape[1]
    return theta[:p, :], theta[p:, :]


def paper_rls_normal_equations_from_rollout(
    z0: np.ndarray,
    u_horizon: np.ndarray,
    true_z: np.ndarray,
    a_matrix: np.ndarray,
    b_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # Accumulate the shifted no-ridge refit from the Sayed-Lucia RLS baseline.
    p = a_matrix.shape[0]
    cdim = b_matrix.shape[0]
    gram = np.zeros((p + cdim, p + cdim), dtype=float)
    rhs = np.zeros((p + cdim, p), dtype=float)
    zhat = z0.copy()

    for h in range(MODEL_HORIZON - 1):
        # Literal shifted refit: regress true z_{k+h+2} on predicted zhat_{k+h}
        # and the shifted control u_{k+h+1}.
        u_shift = u_horizon[:, h + 1, :]
        target_h = true_z[:, h + 1, :]
        gram[:p, :p] += zhat.T @ zhat
        gram[:p, p:] += zhat.T @ u_shift
        gram[p:, :p] += u_shift.T @ zhat
        gram[p:, p:] += u_shift.T @ u_shift
        rhs[:p, :] += zhat.T @ target_h
        rhs[p:, :] += u_shift.T @ target_h

        # Roll forward one predicted lifted step with the unshifted control.
        zhat = zhat @ a_matrix + u_horizon[:, h, :] @ b_matrix

    scale = 1.0 / (z0.shape[0] * (MODEL_HORIZON - 1))
    return scale * gram, scale * rhs


def fit_rls_model() -> tuple[np.ndarray, np.ndarray, dict]:
    print(
        "Fitting Sayed-Lucia fixed-dictionary RLS baseline: "
        f"gamma={RLS_GAMMA:g}, iterations={RLS_NUM_ITERS}, max_windows={RLS_MAX_WINDOWS}"
    )
    total_start = time.perf_counter()
    z0, u_horizon, true_z = rls_training_arrays(RLS_MAX_WINDOWS)
    a_matrix, b_matrix = initial_rls_one_step_ab(z0, u_horizon, true_z)
    rel_fixed_history = []
    rel_step_history = []
    stop_reason = "max_iterations"

    for iteration in range(1, RLS_NUM_ITERS + 1):
        gram, rhs = paper_rls_normal_equations_from_rollout(
            z0,
            u_horizon,
            true_z,
            a_matrix,
            b_matrix,
        )
        theta_tilde = unregularized_lstsq_from_gram(gram, rhs)
        a_tilde = theta_tilde[: z0.shape[1], :]
        b_tilde = theta_tilde[z0.shape[1] :, :]
        denom = max(
            np.sqrt(np.linalg.norm(a_matrix) ** 2 + np.linalg.norm(b_matrix) ** 2),
            1e-12,
        )
        rel_fixed = (
            np.sqrt(np.linalg.norm(a_tilde - a_matrix) ** 2 + np.linalg.norm(b_tilde - b_matrix) ** 2)
            / denom
        )
        rel_step = RLS_GAMMA * rel_fixed
        rel_fixed_history.append(float(rel_fixed))
        rel_step_history.append(float(rel_step))
        a_matrix = (1.0 - RLS_GAMMA) * a_matrix + RLS_GAMMA * a_tilde
        b_matrix = (1.0 - RLS_GAMMA) * b_matrix + RLS_GAMMA * b_tilde
        print(
            f"RLS iteration {iteration}/{RLS_NUM_ITERS}: "
            f"rel_fixed={rel_fixed:.4g}, rel_step={rel_step:.4g}",
            flush=True,
        )
        if rel_fixed < RLS_REL_FIXED_TOL:
            stop_reason = f"rel_fixed_below_{RLS_REL_FIXED_TOL:g}"
            break

    e_rls, f_rls = construct_one_step_condensed(
        a_matrix,
        b_matrix,
        MODEL_HORIZON,
        state_projection_matrix(),
    )
    meta = base_model_meta()
    meta.update(
        {
            "fit": "Sayed-Lucia fixed-dictionary RLS Koopman baseline, no ridge",
            "rls_refit": "shifted predicted-state regression",
            "rls_regularization": "none",
            "rls_gamma": RLS_GAMMA,
            "rls_num_iters": RLS_NUM_ITERS,
            "rls_iterations_run": len(rel_fixed_history),
            "rls_stop_reason": stop_reason,
            "rls_rel_fixed_tol": RLS_REL_FIXED_TOL,
            "rls_rel_fixed_final": rel_fixed_history[-1] if rel_fixed_history else None,
            "rls_rel_step_final": rel_step_history[-1] if rel_step_history else None,
            "rls_rel_fixed_history": rel_fixed_history,
            "rls_rel_step_history": rel_step_history,
            "rls_windows": int(z0.shape[0]),
            "rls_total_seconds": time.perf_counter() - total_start,
            "spectral_radius_a": float(np.max(np.abs(np.linalg.eigvals(a_matrix)))),
        }
    )
    np.savez_compressed(
        RLS_MODEL_CACHE,
        E_rls=e_rls,
        F_rls=f_rls,
        A_rls=a_matrix,
        B_rls=b_matrix,
        meta_json=json.dumps(meta),
    )
    print(f"Saved RLS model: {RLS_MODEL_CACHE}")
    return e_rls, f_rls, meta


def load_or_fit_rls_model() -> tuple[np.ndarray, np.ndarray, dict]:
    if RLS_MODEL_CACHE.exists() and not REFIT_MODELS:
        with np.load(RLS_MODEL_CACHE, allow_pickle=True) as data:
            meta = read_model_meta(data)
            print("Loaded cached RLS model:", meta)
            return data["E_rls"], data["F_rls"], meta
    return fit_rls_model()


def base_model_meta() -> dict:
    return {
        "horizon": MODEL_HORIZON,
        "ridge": RIDGE,
        "nx": NX,
        "n_controls": N_CONTROLS,
        "multistep_window_mode": "sliding",
        "one_step_window_mode": "matched_multistep_starts",
    }
"""
)


code(
    r"""
def ensure_numpy_pickle_compat() -> None:
    if hasattr(np, "_core"):
        return
    import numpy.core as numpy_core
    import numpy.core.multiarray as numpy_core_multiarray

    sys.modules.setdefault("numpy._core", numpy_core)
    sys.modules.setdefault("numpy._core.multiarray", numpy_core_multiarray)


def read_model_meta(data) -> dict:
    if "meta_json" in data.files:
        return json.loads(str(data["meta_json"].item()))
    ensure_numpy_pickle_compat()
    return dict(data["meta"].item())


def load_model_cache() -> Optional[dict]:
    if MODEL_CACHE.exists() and not REFIT_MODELS:
        with np.load(MODEL_CACHE, allow_pickle=True) as data:
            cache = {key: data[key] for key in ("E_os", "F_os", "E_ms", "F_ms") if key in data.files}
            cache["meta"] = read_model_meta(data)
            return cache
    return None


def load_elastic_net_model_cache() -> Optional[dict]:
    if not ELASTIC_NET_MODEL_CACHE.exists():
        return None
    with np.load(ELASTIC_NET_MODEL_CACHE, allow_pickle=True) as data:
        cache = {key: data[key] for key in ("E_en", "F_en") if key in data.files}
        cache["meta"] = read_model_meta(data)
        return cache


def save_model_cache(
    e_os: np.ndarray,
    f_os: np.ndarray,
    e_ms: np.ndarray,
    f_ms: np.ndarray,
    meta: dict,
) -> None:
    np.savez_compressed(
        MODEL_CACHE,
        E_os=e_os,
        F_os=f_os,
        E_ms=e_ms,
        F_ms=f_ms,
        meta_json=json.dumps(meta),
    )
    print(f"Saved {MODEL_CACHE}")
"""
)


code(
    r"""
def fit_one_step_model() -> tuple[np.ndarray, np.ndarray, dict]:
    if X_TRAIN is None or Y_TRAIN is None or U_TRAIN is None:
        raise FileNotFoundError(f"Training data is required to fit models: {DATA_PATH}")
    p = observable_dimension()
    cx = state_projection_matrix()
    print(
        f"Fitting one-step model for H={MODEL_HORIZON}, ridge={RIDGE:g} "
        "using matched multi-step starts..."
    )
    total_start = time.perf_counter()
    stage_start = time.perf_counter()
    one_gram, one_rhs = compute_one_step_normal_equations(X_TRAIN, Y_TRAIN, U_TRAIN, p)
    compute_seconds = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    theta_os = solve_from_normal_equations(one_gram, one_rhs, RIDGE)
    solve_seconds = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    a_os = theta_os[:p, :]
    b_os = theta_os[p:, :]
    e_os, f_os = construct_one_step_condensed(a_os, b_os, MODEL_HORIZON, cx)
    construct_seconds = time.perf_counter() - stage_start
    total_seconds = time.perf_counter() - total_start

    meta = base_model_meta()
    meta.update(
        {
            "one_step_compute_seconds": compute_seconds,
            "one_step_solve_seconds": solve_seconds,
            "one_step_construct_seconds": construct_seconds,
            "one_step_total_seconds": total_seconds,
        }
    )
    print(
        "One-step timing: "
        f"compute={compute_seconds:.3f}s, "
        f"solve={solve_seconds:.3f}s, "
        f"construct={construct_seconds:.3f}s, "
        f"total={total_seconds:.3f}s"
    )
    return e_os, f_os, meta


def fit_multistep_model() -> tuple[np.ndarray, np.ndarray, dict]:
    if X_TRAIN is None or Y_TRAIN is None or U_TRAIN is None:
        raise FileNotFoundError(f"Training data is required to fit models: {DATA_PATH}")
    p = observable_dimension()
    print(
        f"Fitting direct multi-step model for H={MODEL_HORIZON}, ridge={RIDGE:g} "
        "with sliding windows..."
    )
    total_start = time.perf_counter()
    stage_start = time.perf_counter()
    multi_gram, multi_rhs = compute_multistep_normal_equations(
        X_TRAIN,
        Y_TRAIN,
        U_TRAIN,
        MODEL_HORIZON,
        p,
    )
    compute_seconds = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    e_ms = np.zeros((MODEL_HORIZON * NX, p), dtype=float)
    f_ms = np.zeros((MODEL_HORIZON * NX, MODEL_HORIZON * N_CONTROLS), dtype=float)
    for h in range(MODEL_HORIZON):
        rows = slice(h * NX, (h + 1) * NX)
        target_cols = rows
        control_cols = p + np.arange((h + 1) * N_CONTROLS)
        cols = np.r_[np.arange(p), control_cols]
        theta_h = solve_from_normal_equations(
            multi_gram[np.ix_(cols, cols)],
            multi_rhs[cols, target_cols],
            RIDGE,
        )
        e_ms[rows, :] = theta_h[:p, :].T
        f_ms[rows, : (h + 1) * N_CONTROLS] = theta_h[p:, :].T
    solve_seconds = time.perf_counter() - stage_start
    total_seconds = time.perf_counter() - total_start

    meta = base_model_meta()
    meta.update(
        {
            "multi_step_compute_seconds": compute_seconds,
            "multi_step_solve_seconds": solve_seconds,
            "multi_step_total_seconds": total_seconds,
            "multi_step_fit": "causal horizon-wise ridge",
        }
    )
    print(
        "Multi-step timing: "
        f"compute={compute_seconds:.3f}s, "
        f"solve={solve_seconds:.3f}s, "
        f"total={total_seconds:.3f}s"
    )
    return e_ms, f_ms, meta


def fit_or_load_one_step_model(cache: Optional[dict]) -> tuple[np.ndarray, np.ndarray, dict, bool]:
    if cache is not None and {"E_os", "F_os"} <= cache.keys():
        print("Loaded cached one-step model:", cache["meta"])
        return cache["E_os"], cache["F_os"], dict(cache["meta"]), True
    e_os, f_os, meta = fit_one_step_model()
    return e_os, f_os, meta, False


def fit_or_load_multistep_model(cache: Optional[dict]) -> tuple[np.ndarray, np.ndarray, dict, bool]:
    if cache is not None and {"E_ms", "F_ms"} <= cache.keys():
        print("Loaded cached multi-step model:", cache["meta"])
        return cache["E_ms"], cache["F_ms"], dict(cache["meta"]), True
    e_ms, f_ms, meta = fit_multistep_model()
    return e_ms, f_ms, meta, False


MODEL_CACHE_DATA = load_model_cache()
E_OS, F_OS, ONE_STEP_META, ONE_STEP_LOADED = fit_or_load_one_step_model(MODEL_CACHE_DATA)
E_MS, F_MS, MULTI_STEP_META, MULTI_STEP_LOADED = fit_or_load_multistep_model(MODEL_CACHE_DATA)
E_RLS, F_RLS, RLS_META = load_or_fit_rls_model()

MODEL_META = base_model_meta()
MODEL_META.update(ONE_STEP_META)
MODEL_META.update(MULTI_STEP_META)

if not (ONE_STEP_LOADED and MULTI_STEP_LOADED):
    save_model_cache(E_OS, F_OS, E_MS, F_MS, MODEL_META)

print("E_OS", E_OS.shape, "F_OS", F_OS.shape)
print("E_RLS", E_RLS.shape, "F_RLS", F_RLS.shape)
print("E_MS", E_MS.shape, "F_MS", F_MS.shape)

ELASTIC_NET_CACHE_DATA = load_elastic_net_model_cache()
if ELASTIC_NET_CACHE_DATA is not None and {"E_en", "F_en"} <= ELASTIC_NET_CACHE_DATA.keys():
    E_EN = ELASTIC_NET_CACHE_DATA["E_en"]
    F_EN = ELASTIC_NET_CACHE_DATA["F_en"]
    ELASTIC_NET_META = dict(ELASTIC_NET_CACHE_DATA["meta"])
    print("Loaded cached elastic-net model:", ELASTIC_NET_META)
    print("E_EN", E_EN.shape, "F_EN", F_EN.shape)
else:
    E_EN = None
    F_EN = None
    ELASTIC_NET_META = {}
    if MPC_MODEL_TO_PLOT == "elastic-net":
        raise FileNotFoundError(f"Elastic-net cache required for plotting was not found: {ELASTIC_NET_MODEL_CACHE}")

if E_EN is not None:
    ELASTIC_NET_COL_INF = np.max(np.abs(E_EN), axis=0)
    PRUNED_ELASTIC_NET_KEEP = ELASTIC_NET_COL_INF >= PRUNED_ELASTIC_NET_THRESHOLD
    E_EN_PRUNED = E_EN.copy()
    E_EN_PRUNED[:, ~PRUNED_ELASTIC_NET_KEEP] = 0.0
    F_EN_PRUNED = F_EN
    PRUNED_ELASTIC_NET_TOTAL = int(PRUNED_ELASTIC_NET_KEEP.size)
    PRUNED_ELASTIC_NET_KEPT = int(np.count_nonzero(PRUNED_ELASTIC_NET_KEEP))
    PRUNED_ELASTIC_NET_PRUNED = PRUNED_ELASTIC_NET_TOTAL - PRUNED_ELASTIC_NET_KEPT
    print(
        "Pruned elastic-net observables: "
        f"{PRUNED_ELASTIC_NET_KEPT}/{PRUNED_ELASTIC_NET_TOTAL} kept "
        f"at threshold={PRUNED_ELASTIC_NET_THRESHOLD:g}"
    )
else:
    E_EN_PRUNED = None
    F_EN_PRUNED = None
    PRUNED_ELASTIC_NET_TOTAL = 0
    PRUNED_ELASTIC_NET_KEPT = 0
    PRUNED_ELASTIC_NET_PRUNED = 0
"""
)


markdown(
    r"""
## Fixed-$R$ MPC rollout for one selected initial condition

The target is the spatially uniform `+1` state. `X0_INDEX = 0` is reproduced
from `allen_cahn_narrow_w004_h30_m6_eval_x0_index0.npz`, a small tracked file
containing only the plotted initial condition. The legacy Allen-Cahn evaluation
dataset and full training dataset remain fallbacks, but the cached `E,F`
matrices plus this eval file are sufficient to regenerate the paper-facing
closed-loop plots.

The zero-control baseline simply simulates the same plant with
`u_k = 0` for all six actuator channels. It answers whether the Allen-Cahn
state would naturally approach the `+1` target without control.

The true-model NMPC baseline solves the finite-horizon nonlinear program
directly with the RK4-discretized Allen-Cahn dynamics,

$$
\min_{|u_{k,j}| \le 0.25}
\sum_{k=0}^{H-1}
\left[
\frac{1}{N_x}\|x_{k+1} - x_\star\|_2^2
+ R\|u_k\|_2^2
\right],
$$

subject to `x_{k+1} = f_{\rm RK4}(x_k, u_k)`. There is no closed-form LQR
solution here because the dynamics are nonlinear and the controls are boxed, so
the baseline uses L-BFGS-B with an exact adjoint gradient through the RK4 step.
"""
)


code(
    r"""
@dataclass
class Rollout:
    states: np.ndarray
    controls: np.ndarray
    rms_errors: np.ndarray
    control_norms: np.ndarray


def difference_penalty_matrix(horizon: int, n_controls: int) -> np.ndarray:
    if horizon <= 1:
        return np.zeros((0, horizon * n_controls), dtype=float)
    dmat = np.zeros(((horizon - 1) * n_controls, horizon * n_controls), dtype=float)
    for k in range(horizon - 1):
        rows = slice(k * n_controls, (k + 1) * n_controls)
        cols0 = slice(k * n_controls, (k + 1) * n_controls)
        cols1 = slice((k + 1) * n_controls, (k + 2) * n_controls)
        dmat[rows, cols1] = np.eye(n_controls)
        dmat[rows, cols0] = -np.eye(n_controls)
    return dmat


def build_qp_cache(f_model: np.ndarray, r_scale: float) -> tuple[np.ndarray, float]:
    state_weight = np.ones(f_model.shape[0]) / NX
    r_weight = np.ones(f_model.shape[1]) * r_scale
    fw = f_model * state_weight[:, None]
    gmat = f_model.T @ fw + np.diag(r_weight)
    if MOVE_SCALE > 0:
        dmat = difference_penalty_matrix(MODEL_HORIZON, N_CONTROLS)
        gmat = gmat + MOVE_SCALE * (dmat.T @ dmat)
    gmat = 0.5 * (gmat + gmat.T)
    lipschitz = 2.0 * max(np.linalg.eigvalsh(gmat).max(), 1e-12)
    return gmat, 1.0 / lipschitz


def solve_box_qp_fista(
    gmat: np.ndarray,
    hvec: np.ndarray,
    step: float,
    warm: Optional[np.ndarray],
) -> np.ndarray:
    if warm is None:
        uvec = np.zeros_like(hvec)
    else:
        uvec = np.clip(warm.copy(), -CONTROL_BOUND, CONTROL_BOUND)
    yvec = uvec.copy()
    tval = 1.0
    for _ in range(PG_MAX_ITER):
        grad = 2.0 * (gmat @ yvec + hvec)
        u_next = np.clip(yvec - step * grad, -CONTROL_BOUND, CONTROL_BOUND)
        if np.linalg.norm(u_next - uvec) <= PG_TOL * max(1.0, np.linalg.norm(uvec)):
            uvec = u_next
            break
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * tval * tval))
        yvec = u_next + ((tval - 1.0) / t_next) * (u_next - uvec)
        uvec = u_next
        tval = t_next
    return uvec


def shifted_warm_start(u_flat: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if u_flat is None:
        return None
    u_plan = u_flat.reshape(MODEL_HORIZON, N_CONTROLS)
    return np.vstack([u_plan[1:], u_plan[-1:]]).reshape(-1)


def run_closed_loop(
    x0: np.ndarray,
    e_model: np.ndarray,
    f_model: np.ndarray,
    r_scale: float,
    n_steps: int,
) -> Rollout:
    target = np.ones(NX) * TARGET_VALUE
    lap = periodic_laplacian_matrix(NX, 1.0 / NX)
    gmat, qstep = build_qp_cache(f_model, r_scale)
    state_ref = np.tile(target.reshape(1, -1), (MODEL_HORIZON, 1)).reshape(-1)
    state_weight = np.ones(MODEL_HORIZON * NX) / NX

    states = np.zeros((n_steps + 1, NX), dtype=float)
    controls = np.zeros((n_steps, N_CONTROLS), dtype=float)
    rms_errors = np.zeros(n_steps + 1, dtype=float)
    control_norms = np.zeros(n_steps + 1, dtype=float)

    x = x0.copy()
    states[0] = x
    rms_errors[0] = np.sqrt(np.mean((x - target) ** 2))
    warm = None

    for step_idx in range(n_steps):
        z_now = psi_x(x).reshape(-1)
        offset = e_model @ z_now - state_ref
        hvec = f_model.T @ (state_weight * offset)
        u_flat = solve_box_qp_fista(gmat, hvec, qstep, warm)
        warm = shifted_warm_start(u_flat)

        u0 = u_flat[:N_CONTROLS]
        x = rk4_step(x, u0, DT, lap, ACTUATORS, EPSILON)

        controls[step_idx] = u0
        states[step_idx + 1] = x
        rms_errors[step_idx + 1] = np.sqrt(np.mean((x - target) ** 2))
        control_norms[step_idx + 1] = np.linalg.norm(u0)

    return Rollout(states=states, controls=controls, rms_errors=rms_errors, control_norms=control_norms)


def run_zero_control_rollout(x0: np.ndarray, n_steps: int) -> Rollout:
    target = np.ones(NX) * TARGET_VALUE
    lap = periodic_laplacian_matrix(NX, 1.0 / NX)
    states = np.zeros((n_steps + 1, NX), dtype=float)
    controls = np.zeros((n_steps, N_CONTROLS), dtype=float)
    rms_errors = np.zeros(n_steps + 1, dtype=float)
    control_norms = np.zeros(n_steps + 1, dtype=float)

    x = x0.copy()
    states[0] = x
    rms_errors[0] = np.sqrt(np.mean((x - target) ** 2))
    zero_u = np.zeros(N_CONTROLS, dtype=float)
    for step_idx in range(n_steps):
        x = rk4_step(x, zero_u, DT, lap, ACTUATORS, EPSILON)
        states[step_idx + 1] = x
        rms_errors[step_idx + 1] = np.sqrt(np.mean((x - target) ** 2))

    return Rollout(states=states, controls=controls, rms_errors=rms_errors, control_norms=control_norms)


def allen_cahn_rhs_vjp(
    state: np.ndarray,
    adjoint: np.ndarray,
    lap: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    return epsilon**2 * (lap.T @ adjoint) + (1.0 - 3.0 * state**2) * adjoint


def rk4_step_with_tape(
    state: np.ndarray,
    control: np.ndarray,
    dt: float,
    lap: np.ndarray,
    actuators: np.ndarray,
    epsilon: float,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    k1 = allen_cahn_rhs(state, control, lap, actuators, epsilon)
    x2 = state + 0.5 * dt * k1
    k2 = allen_cahn_rhs(x2, control, lap, actuators, epsilon)
    x3 = state + 0.5 * dt * k2
    k3 = allen_cahn_rhs(x3, control, lap, actuators, epsilon)
    x4 = state + dt * k3
    k4 = allen_cahn_rhs(x4, control, lap, actuators, epsilon)
    next_state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return next_state, (state.copy(), x2, x3, x4)


def rk4_step_vjp(
    tape: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    next_adjoint: np.ndarray,
    dt: float,
    lap: np.ndarray,
    actuators: np.ndarray,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray]:
    state, x2, x3, x4 = tape
    state_adjoint = next_adjoint.copy()
    control_adjoint = np.zeros(N_CONTROLS, dtype=float)

    k1_adjoint = (dt / 6.0) * next_adjoint
    k2_adjoint = (dt / 3.0) * next_adjoint
    k3_adjoint = (dt / 3.0) * next_adjoint
    k4_adjoint = (dt / 6.0) * next_adjoint

    x4_adjoint = allen_cahn_rhs_vjp(x4, k4_adjoint, lap, epsilon)
    control_adjoint += actuators.T @ k4_adjoint
    state_adjoint += x4_adjoint
    k3_adjoint += dt * x4_adjoint

    x3_adjoint = allen_cahn_rhs_vjp(x3, k3_adjoint, lap, epsilon)
    control_adjoint += actuators.T @ k3_adjoint
    state_adjoint += x3_adjoint
    k2_adjoint += 0.5 * dt * x3_adjoint

    x2_adjoint = allen_cahn_rhs_vjp(x2, k2_adjoint, lap, epsilon)
    control_adjoint += actuators.T @ k2_adjoint
    state_adjoint += x2_adjoint
    k1_adjoint += 0.5 * dt * x2_adjoint

    state_adjoint += allen_cahn_rhs_vjp(state, k1_adjoint, lap, epsilon)
    control_adjoint += actuators.T @ k1_adjoint
    return state_adjoint, control_adjoint


def nmpc_objective_and_gradient(
    u_flat: np.ndarray,
    x0: np.ndarray,
    target: np.ndarray,
    lap: np.ndarray,
    actuators: np.ndarray,
    r_scale: float,
) -> tuple[float, np.ndarray]:
    u_plan = np.asarray(u_flat, dtype=float).reshape(MODEL_HORIZON, N_CONTROLS)
    states = []
    tapes = []
    objective = 0.0
    x = x0.copy()

    for k in range(MODEL_HORIZON):
        x, tape = rk4_step_with_tape(x, u_plan[k], DT, lap, actuators, EPSILON)
        states.append(x)
        tapes.append(tape)
        objective += float(np.mean((x - target) ** 2) + r_scale * np.dot(u_plan[k], u_plan[k]))

    grad_plan = np.zeros_like(u_plan)
    next_adjoint = np.zeros(NX, dtype=float)
    for k in range(MODEL_HORIZON - 1, -1, -1):
        state_adjoint = next_adjoint + (2.0 / NX) * (states[k] - target)
        next_adjoint, control_adjoint = rk4_step_vjp(
            tapes[k],
            state_adjoint,
            DT,
            lap,
            actuators,
            EPSILON,
        )
        grad_plan[k] = 2.0 * r_scale * u_plan[k] + control_adjoint

    return objective, grad_plan.reshape(-1)


def solve_nmpc_plan(
    x: np.ndarray,
    warm: Optional[np.ndarray],
    target: np.ndarray,
    lap: np.ndarray,
    actuators: np.ndarray,
    r_scale: float,
) -> tuple[np.ndarray, dict]:
    if warm is None:
        initial = np.zeros(MODEL_HORIZON * N_CONTROLS, dtype=float)
    else:
        initial = np.clip(warm.copy(), -CONTROL_BOUND, CONTROL_BOUND)

    def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
        return nmpc_objective_and_gradient(flat, x, target, lap, actuators, r_scale)

    result = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        bounds=[(-CONTROL_BOUND, CONTROL_BOUND)] * initial.size,
        options={
            "maxiter": NMPC_MAX_ITER,
            "ftol": NMPC_FTOL,
            "gtol": NMPC_GTOL,
            "maxls": NMPC_MAX_LINESEARCH,
        },
    )
    plan = np.clip(result.x, -CONTROL_BOUND, CONTROL_BOUND)
    info = {
        "success": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "nit": int(result.nit),
        "nfev": int(result.nfev),
        "objective": float(result.fun),
    }
    return plan, info


def run_nmpc_closed_loop(
    x0: np.ndarray,
    r_scale: float,
    n_steps: int,
) -> tuple[Rollout, dict]:
    target = np.ones(NX) * TARGET_VALUE
    lap = periodic_laplacian_matrix(NX, 1.0 / NX)
    states = np.zeros((n_steps + 1, NX), dtype=float)
    controls = np.zeros((n_steps, N_CONTROLS), dtype=float)
    rms_errors = np.zeros(n_steps + 1, dtype=float)
    control_norms = np.zeros(n_steps + 1, dtype=float)
    solver_rows = []

    x = x0.copy()
    states[0] = x
    rms_errors[0] = np.sqrt(np.mean((x - target) ** 2))
    warm = None

    for step_idx in range(n_steps):
        plan, info = solve_nmpc_plan(x, warm, target, lap, ACTUATORS, r_scale)
        warm = shifted_warm_start(plan)
        u0 = plan[:N_CONTROLS]
        x = rk4_step(x, u0, DT, lap, ACTUATORS, EPSILON)

        controls[step_idx] = u0
        states[step_idx + 1] = x
        rms_errors[step_idx + 1] = np.sqrt(np.mean((x - target) ** 2))
        control_norms[step_idx + 1] = np.linalg.norm(u0)
        solver_rows.append({"step": step_idx, **info})

        if (step_idx + 1) % 50 == 0 or step_idx == 0:
            print(
                f"NMPC step {step_idx + 1}/{n_steps}: "
                f"rms={rms_errors[step_idx + 1]:.4g}, "
                f"nit={info['nit']}, success={info['success']}"
            )

    diagnostics = {
        "solver_rows": solver_rows,
        "success_fraction": float(np.mean([row["success"] for row in solver_rows])),
        "mean_iterations": float(np.mean([row["nit"] for row in solver_rows])),
        "max_iterations": int(np.max([row["nit"] for row in solver_rows])),
    }
    return (
        Rollout(states=states, controls=controls, rms_errors=rms_errors, control_norms=control_norms),
        diagnostics,
    )


def load_evaluation_x0(x0_index: int) -> tuple[np.ndarray, str]:
    if EVAL_X0_PATH.exists():
        with np.load(EVAL_X0_PATH, allow_pickle=True) as eval_data:
            eval_index = int(eval_data["x0_index"])
            if x0_index != eval_index:
                raise ValueError(
                    f"{EVAL_X0_PATH.name} contains x0_index={eval_index}, "
                    f"but X0_INDEX={x0_index}. Use X0_INDEX={eval_index} "
                    "or provide a matching evaluation file."
                )
            return eval_data["x0"].copy(), f"{EVAL_X0_PATH.name}:x0_index={eval_index}"

    if LEGACY_EVAL_PATH.exists():
        with np.load(LEGACY_EVAL_PATH, allow_pickle=True) as legacy:
            legacy_x = legacy["X"]
            if x0_index < 0 or x0_index >= legacy_x.shape[0]:
                raise ValueError(f"X0_INDEX must be in 0..{legacy_x.shape[0] - 1}")
            return legacy_x[x0_index, :, 0].copy(), f"{LEGACY_EVAL_PATH.name}:X[{x0_index}, :, 0]"

    if X_TRAIN is None:
        raise FileNotFoundError(
            "No evaluation initial condition source is available. "
            f"Provide {EVAL_X0_PATH}, {LEGACY_EVAL_PATH}, or the training data at {DATA_PATH}."
        )
    if x0_index < 0 or x0_index >= X_TRAIN.shape[0]:
        raise ValueError(f"X0_INDEX must be in 0..{X_TRAIN.shape[0] - 1}")
    return X_TRAIN[x0_index, :, 0].copy(), f"{DATA_PATH.name}:X[{x0_index}, :, 0]"


def safe_model_key(model_name: str) -> str:
    return (
        model_name.replace("-", "_")
        .replace(" ", "_")
        .replace("=", "")
        .replace(",", "")
        .replace(".", "p")
    )


MPC_MODEL_OPTIONS = {
    "ridge": ("ridge MPC", E_MS, F_MS),
    "elastic-net": (f"elastic-net tau={ELASTIC_NET_TAU:g}, beta={ELASTIC_NET_BETA:g} MPC", E_EN, F_EN),
}
if MPC_MODEL_TO_PLOT not in MPC_MODEL_OPTIONS:
    raise ValueError(f"MPC_MODEL_TO_PLOT must be one of {sorted(MPC_MODEL_OPTIONS)}")

selected_mpc_label, selected_e_model, selected_f_model = MPC_MODEL_OPTIONS[MPC_MODEL_TO_PLOT]
if selected_e_model is None or selected_f_model is None:
    raise ValueError(f"Selected MPC model is unavailable: {MPC_MODEL_TO_PLOT}")

PRUNED_ELASTIC_NET_LABEL = f"pruned elastic-net threshold={PRUNED_ELASTIC_NET_THRESHOLD:g} MPC"
if E_EN_PRUNED is None or F_EN_PRUNED is None:
    raise ValueError("Pruned elastic-net model is unavailable because the elastic-net cache is unavailable.")

ZERO_CONTROL_LABEL = "zero control"
RLS_LABEL = "RLS MPC"
NMPC_LABEL = "true-model NMPC"

x0, x0_label = load_evaluation_x0(X0_INDEX)
target = np.ones(NX) * TARGET_VALUE
print("Initial condition:", x0_label)
print(f"Initial RMS error: {np.sqrt(np.mean((x0 - target) ** 2)):.4f}")
print(f"Running fixed-R MPC: R_SCALE={R_SCALE:g}, steps={CLOSED_LOOP_STEPS}, selected={selected_mpc_label}")

start = time.perf_counter()
ROLLOUTS = {
    ZERO_CONTROL_LABEL: run_zero_control_rollout(x0, CLOSED_LOOP_STEPS),
    "single-step": run_closed_loop(x0, E_OS, F_OS, R_SCALE, CLOSED_LOOP_STEPS),
    RLS_LABEL: run_closed_loop(x0, E_RLS, F_RLS, R_SCALE, CLOSED_LOOP_STEPS),
    selected_mpc_label: run_closed_loop(x0, selected_e_model, selected_f_model, R_SCALE, CLOSED_LOOP_STEPS),
    PRUNED_ELASTIC_NET_LABEL: run_closed_loop(x0, E_EN_PRUNED, F_EN_PRUNED, R_SCALE, CLOSED_LOOP_STEPS),
}
NMPC_DIAGNOSTICS = {}
if RUN_NMPC_BASELINE:
    nmpc_start = time.perf_counter()
    nmpc_rollout, NMPC_DIAGNOSTICS = run_nmpc_closed_loop(x0, R_SCALE, CLOSED_LOOP_STEPS)
    NMPC_DIAGNOSTICS["total_seconds"] = time.perf_counter() - nmpc_start
    ROLLOUTS[NMPC_LABEL] = nmpc_rollout
print(f"Closed-loop rollouts finished in {time.perf_counter() - start:.1f}s")
"""
)


code(
    r"""
summary_rows = []
trapz = getattr(np, "trapezoid", np.trapz)
for model_name, rollout in ROLLOUTS.items():
    auc_rms = float(trapz(rollout.rms_errors, dx=1.0))
    summary_rows.append(
        {
            "model": model_name,
            "x0_index": X0_INDEX,
            "R_scale": R_SCALE,
            "steps": CLOSED_LOOP_STEPS,
            "initial_rms": float(rollout.rms_errors[0]),
            "final_rms": float(rollout.rms_errors[-1]),
            "mean_rms": float(np.mean(rollout.rms_errors)),
            "auc_rms": auc_rms,
            "mean_control_l2": float(np.mean(rollout.control_norms[1:])),
            "max_control_l2": float(np.max(rollout.control_norms[1:])),
        }
    )

if pd is not None:
    display(pd.DataFrame(summary_rows))
    if NMPC_DIAGNOSTICS:
        display(pd.DataFrame(NMPC_DIAGNOSTICS["solver_rows"]).describe(include="all"))
else:
    for row in summary_rows:
        print(row)
    if NMPC_DIAGNOSTICS:
        print("NMPC diagnostics:", {key: value for key, value in NMPC_DIAGNOSTICS.items() if key != "solver_rows"})

rollout_payload = {}
for model_name, rollout in ROLLOUTS.items():
    key = safe_model_key(model_name)
    rollout_payload[f"{key}_states"] = rollout.states
    rollout_payload[f"{key}_controls"] = rollout.controls
    rollout_payload[f"{key}_rms"] = rollout.rms_errors
    rollout_payload[f"{key}_control_norms"] = rollout.control_norms

if NMPC_DIAGNOSTICS:
    rollout_payload["nmpc_solver_success"] = np.asarray(
        [row["success"] for row in NMPC_DIAGNOSTICS["solver_rows"]],
        dtype=bool,
    )
    rollout_payload["nmpc_solver_iterations"] = np.asarray(
        [row["nit"] for row in NMPC_DIAGNOSTICS["solver_rows"]],
        dtype=int,
    )
    rollout_payload["nmpc_solver_objective"] = np.asarray(
        [row["objective"] for row in NMPC_DIAGNOSTICS["solver_rows"]],
        dtype=float,
    )

np.savez_compressed(
    RESULT_DIR / f"{FIG_PREFIX}_closed_loop_rollouts.npz",
    **rollout_payload,
    x0=x0,
    grid=GRID,
    r_scale=R_SCALE,
    x0_index=X0_INDEX,
    mpc_model_to_plot=MPC_MODEL_TO_PLOT,
)
print("Saved rollout arrays.")
"""
)


markdown(
    r"""
## Figures

The cells below write the figures into the experiment `figures/` directory and
also display them inline.
"""
)


code(
    r"""
MODEL_COLORS = {
    ZERO_CONTROL_LABEL: "#7c2d12",
    "single-step": "#c64a4a",
    RLS_LABEL: "#7B2CBF",
    "ridge MPC": "#c64a4a",
    f"elastic-net tau={ELASTIC_NET_TAU:g}, beta={ELASTIC_NET_BETA:g} MPC": "#3b6fb6",
    PRUNED_ELASTIC_NET_LABEL: "#2f8f63",
    NMPC_LABEL: "#111827",
}
MODEL_LINESTYLES = {
    ZERO_CONTROL_LABEL: ":",
    "single-step": "--",
    RLS_LABEL: ":",
    "ridge MPC": "--",
    f"elastic-net tau={ELASTIC_NET_TAU:g}, beta={ELASTIC_NET_BETA:g} MPC": "-",
    PRUNED_ELASTIC_NET_LABEL: "--",
    NMPC_LABEL: "-.",
}


def save_and_show(fig: plt.Figure, filename: str) -> None:
    out = FIG_DIR / filename
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.show()
    print("Saved", out)


def plot_rms_error() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for model_name, rollout in ROLLOUTS.items():
        ax.plot(
            rollout.rms_errors,
            lw=2.2,
            color=MODEL_COLORS.get(model_name, "#3b6fb6"),
            linestyle=MODEL_LINESTYLES.get(model_name, "-"),
            label=model_name,
        )
    ax.set_xlabel("MPC step")
    ax.set_ylabel("RMS error from +1 target")
    ax.set_title(f"Allen-Cahn closed-loop RMS, x0={X0_INDEX}, R={R_SCALE:g}")
    ax.grid(True, alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_and_show(fig, f"{FIG_PREFIX}_target_error.jpg")


def plot_control_magnitude() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    steps = np.arange(CLOSED_LOOP_STEPS + 1)
    for model_name, rollout in ROLLOUTS.items():
        ax.plot(
            steps,
            rollout.control_norms,
            lw=2.0,
            color=MODEL_COLORS.get(model_name, "#3b6fb6"),
            linestyle=MODEL_LINESTYLES.get(model_name, "-"),
            label=model_name,
        )
    ax.set_xlabel("MPC step")
    ax.set_ylabel(r"applied control $\ell_2$ norm")
    ax.set_title(f"Applied control magnitude, x0={X0_INDEX}, R={R_SCALE:g}")
    ax.grid(True, alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_and_show(fig, f"{FIG_PREFIX}_control_magnitude.jpg")


plot_rms_error()
plot_control_magnitude()
"""
)


markdown(
    r"""
## Open-loop prediction errors

For each MPC rollout below, we measure the model's open-loop prediction error
over the MPC horizon. At each closed-loop time index `t`, we take the true
state `x_t`, feed the next `MODEL_HORIZON` controls from that controller's
closed-loop trajectory into the corresponding prediction model, and compare
against the true RK4 Allen-Cahn rollout under that same control sequence.

For the true-model NMPC baseline, the prediction model is the same RK4 plant
used for evaluation, so its open-loop prediction error is numerically zero.
"""
)


code(
    r"""
def true_open_loop_future(
    x_start: np.ndarray,
    control_sequence: np.ndarray,
) -> np.ndarray:
    lap = periodic_laplacian_matrix(NX, 1.0 / NX)
    future = np.zeros((control_sequence.shape[0], NX), dtype=float)
    x = x_start.copy()
    for k, control in enumerate(control_sequence):
        x = rk4_step(x, control, DT, lap, ACTUATORS, EPSILON)
        future[k] = x
    return future


def learned_open_loop_future(
    x_start: np.ndarray,
    control_sequence: np.ndarray,
    e_model: np.ndarray,
    f_model: np.ndarray,
) -> np.ndarray:
    z0 = psi_x(x_start).reshape(-1)
    u_flat = np.asarray(control_sequence, dtype=float).reshape(-1)
    return (e_model @ z0 + f_model @ u_flat).reshape(MODEL_HORIZON, NX)


OPEN_LOOP_MPC_MODELS = {
    "single-step": (E_OS, F_OS),
    RLS_LABEL: (E_RLS, F_RLS),
    selected_mpc_label: (selected_e_model, selected_f_model),
    PRUNED_ELASTIC_NET_LABEL: (E_EN_PRUNED, F_EN_PRUNED),
}
if RUN_NMPC_BASELINE and NMPC_LABEL in ROLLOUTS:
    OPEN_LOOP_MPC_MODELS[NMPC_LABEL] = (None, None)

OPEN_LOOP_ERRORS = {}
OPEN_LOOP_PREDICTIONS = {}
OPEN_LOOP_TRUTHS = {}
open_loop_summary_rows = []
start_indices = np.arange(0, CLOSED_LOOP_STEPS - MODEL_HORIZON + 1)
horizon_axis = np.arange(1, MODEL_HORIZON + 1)

for model_name, (e_model, f_model) in OPEN_LOOP_MPC_MODELS.items():
    rollout = ROLLOUTS[model_name]
    errors = np.zeros((start_indices.size, MODEL_HORIZON), dtype=float)
    predictions = np.zeros((start_indices.size, MODEL_HORIZON, NX), dtype=float)
    truths = np.zeros_like(predictions)

    for row_idx, start_idx in enumerate(start_indices):
        control_sequence = rollout.controls[start_idx : start_idx + MODEL_HORIZON]
        true_future = true_open_loop_future(rollout.states[start_idx], control_sequence)
        if model_name == NMPC_LABEL:
            predicted_future = true_future.copy()
        else:
            predicted_future = learned_open_loop_future(
                rollout.states[start_idx],
                control_sequence,
                e_model,
                f_model,
            )
        predictions[row_idx] = predicted_future
        truths[row_idx] = true_future
        errors[row_idx] = np.sqrt(np.mean((predicted_future - true_future) ** 2, axis=1))

    mean_by_horizon = np.mean(errors, axis=0)
    p90_by_horizon = np.percentile(errors, 90, axis=0)
    OPEN_LOOP_ERRORS[model_name] = errors
    OPEN_LOOP_PREDICTIONS[model_name] = predictions
    OPEN_LOOP_TRUTHS[model_name] = truths
    open_loop_summary_rows.append(
        {
            "model": model_name,
            "n_start_indices": int(start_indices.size),
            "mean_error_all_horizons": float(np.mean(errors)),
            "mean_error_horizon_1": float(mean_by_horizon[0]),
            "mean_error_horizon_H": float(mean_by_horizon[-1]),
            "p90_error_horizon_H": float(p90_by_horizon[-1]),
            "max_error": float(np.max(errors)),
        }
    )

open_loop_summary_path = RESULT_DIR / f"{FIG_PREFIX}_open_loop_prediction_error_summary.csv"
if pd is not None:
    pd.DataFrame(open_loop_summary_rows).to_csv(open_loop_summary_path, index=False)
    display(pd.DataFrame(open_loop_summary_rows))
else:
    import csv

    with open_loop_summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(open_loop_summary_rows[0]))
        writer.writeheader()
        writer.writerows(open_loop_summary_rows)
    for row in open_loop_summary_rows:
        print(row)
print("Saved", open_loop_summary_path)

np.savez_compressed(
    RESULT_DIR / f"{FIG_PREFIX}_open_loop_prediction_errors.npz",
    start_indices=start_indices,
    horizon_axis=horizon_axis,
    **{
        f"{safe_model_key(model_name)}_errors": errors
        for model_name, errors in OPEN_LOOP_ERRORS.items()
    },
)
print("Saved open-loop prediction-error arrays.")
"""
)


code(
    r"""
fig, ax = plt.subplots(figsize=(7.4, 4.4))
for model_name, errors in OPEN_LOOP_ERRORS.items():
    mean_by_horizon = np.mean(errors, axis=0)
    p10_by_horizon = np.percentile(errors, 10, axis=0)
    p90_by_horizon = np.percentile(errors, 90, axis=0)
    color = MODEL_COLORS.get(model_name, "#3b6fb6")
    linestyle = MODEL_LINESTYLES.get(model_name, "-")
    ax.plot(
        horizon_axis,
        mean_by_horizon,
        lw=2.2,
        color=color,
        linestyle=linestyle,
        label=model_name,
    )
    ax.fill_between(
        horizon_axis,
        p10_by_horizon,
        p90_by_horizon,
        color=color,
        alpha=0.12,
        linewidth=0,
    )

ax.set_xlabel("open-loop prediction horizon")
ax.set_ylabel("RMS model prediction error")
ax.set_title(f"Allen-Cahn open-loop prediction error, x0={X0_INDEX}, R={R_SCALE:g}")
ax.grid(True, alpha=0.35)
ax.legend(frameon=False)
fig.tight_layout()
save_and_show(fig, f"{FIG_PREFIX}_open_loop_prediction_error_by_horizon.jpg")
"""
)


code(
    r"""
def plot_state_and_error_heatmaps(model_name: str) -> None:
    rollout = ROLLOUTS[model_name]
    abs_error = np.abs(rollout.states - TARGET_VALUE)
    vmax_state = max(1.0, float(np.max(np.abs(rollout.states))))
    vmax_error = float(np.max(abs_error))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), sharey=True)
    extent = [0, CLOSED_LOOP_STEPS, GRID[0], GRID[-1]]

    im0 = axes[0].imshow(
        rollout.states.T,
        aspect="auto",
        origin="lower",
        extent=extent,
        cmap="coolwarm",
        vmin=-vmax_state,
        vmax=vmax_state,
    )
    axes[0].set_title(f"{model_name}: state")
    axes[0].set_xlabel("MPC step")
    axes[0].set_ylabel("spatial coordinate")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(
        abs_error.T,
        aspect="auto",
        origin="lower",
        extent=extent,
        cmap="magma",
        vmin=0.0,
        vmax=vmax_error,
    )
    axes[1].set_title(f"{model_name}: absolute error to +1")
    axes[1].set_xlabel("MPC step")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    fig.suptitle(f"Allen-Cahn heatmaps, x0={X0_INDEX}, R={R_SCALE:g}", y=1.02)
    fig.tight_layout()
    save_and_show(fig, f"{FIG_PREFIX}_{safe_model_key(model_name)}_state_error_heatmaps.jpg")


for model_name in ROLLOUTS:
    plot_state_and_error_heatmaps(model_name)
"""
)


code(
    r"""
def plot_control_heatmap(model_name: str) -> None:
    controls = ROLLOUTS[model_name].controls
    vmax = max(CONTROL_BOUND, float(np.max(np.abs(controls))))
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    im = ax.imshow(
        controls.T,
        aspect="auto",
        origin="lower",
        extent=[0, CLOSED_LOOP_STEPS - 1, 0, N_CONTROLS - 1],
        cmap="coolwarm",
        vmin=-vmax,
        vmax=vmax,
    )
    ax.set_xlabel("MPC step")
    ax.set_ylabel("actuator index")
    ax.set_title(f"{model_name}: applied controls, x0={X0_INDEX}, R={R_SCALE:g}")
    fig.colorbar(im, ax=ax, label="control input")
    fig.tight_layout()
    save_and_show(fig, f"{FIG_PREFIX}_{safe_model_key(model_name)}_control_heatmap.jpg")


for model_name in ROLLOUTS:
    plot_control_heatmap(model_name)
"""
)


markdown(
    r"""
## Suggested optional additions

For the paper supplement, the core notebook above is enough for a fixed-case
comparison. Two additions are often useful if space allows:

1. a small actuator-profile plot showing the six narrow control channels; and
2. a one-cell reproducibility table listing `NX`, `N_CONTROLS`, `TRAIN_HORIZON`,
   `MODEL_HORIZON`, `RIDGE`, `ELASTIC_NET_TAU`, `ELASTIC_NET_BETA`,
   `PRUNED_ELASTIC_NET_THRESHOLD`, `MPC_MODEL_TO_PLOT`, `R_SCALE`, `SEED`, and
   the model/data cache paths.
"""
)


code(
    r"""
fig, ax = plt.subplots(figsize=(7.2, 3.4))
for j in range(N_CONTROLS):
    ax.plot(GRID, ACTUATORS[:, j], lw=1.8, label=f"u{j}")
ax.set_xlabel("spatial coordinate")
ax.set_ylabel("normalized actuator profile")
ax.set_title("Six narrow Gaussian actuator profiles")
ax.grid(True, alpha=0.35)
ax.legend(frameon=False, ncol=3)
fig.tight_layout()
save_and_show(fig, f"{FIG_PREFIX}_actuator_profiles.jpg")

reproducibility = {
    "NX": NX,
    "N_CONTROLS": N_CONTROLS,
    "TRAIN_HORIZON": TRAIN_HORIZON,
    "MODEL_HORIZON": MODEL_HORIZON,
    "RIDGE": RIDGE,
    "ELASTIC_NET_TAU": ELASTIC_NET_TAU,
    "ELASTIC_NET_BETA": ELASTIC_NET_BETA,
    "PRUNED_ELASTIC_NET_THRESHOLD": PRUNED_ELASTIC_NET_THRESHOLD,
    "PRUNED_ELASTIC_NET_TOTAL": PRUNED_ELASTIC_NET_TOTAL,
    "PRUNED_ELASTIC_NET_KEPT": PRUNED_ELASTIC_NET_KEPT,
    "PRUNED_ELASTIC_NET_PRUNED": PRUNED_ELASTIC_NET_PRUNED,
    "RLS_GAMMA": RLS_GAMMA,
    "RLS_NUM_ITERS": RLS_NUM_ITERS,
    "RLS_REL_FIXED_TOL": RLS_REL_FIXED_TOL,
    "RLS_MAX_WINDOWS": RLS_MAX_WINDOWS,
    "RLS_ITERATIONS_RUN": RLS_META.get("rls_iterations_run"),
    "RLS_REL_FIXED_FINAL": RLS_META.get("rls_rel_fixed_final"),
    "RLS_WINDOWS": RLS_META.get("rls_windows"),
    "RUN_NMPC_BASELINE": RUN_NMPC_BASELINE,
    "NMPC_MAX_ITER": NMPC_MAX_ITER,
    "NMPC_FTOL": NMPC_FTOL,
    "NMPC_GTOL": NMPC_GTOL,
    "MPC_MODEL_TO_PLOT": MPC_MODEL_TO_PLOT,
    "R_SCALE": R_SCALE,
    "X0_INDEX": X0_INDEX,
    "CLOSED_LOOP_STEPS": CLOSED_LOOP_STEPS,
    "SEED": SEED,
    "DATA_PATH": str(DATA_PATH.relative_to(REPO_ROOT)),
    "EVAL_X0_PATH": str(EVAL_X0_PATH.relative_to(REPO_ROOT)),
    "MODEL_CACHE": str(MODEL_CACHE.relative_to(REPO_ROOT)),
    "ELASTIC_NET_MODEL_CACHE": str(ELASTIC_NET_MODEL_CACHE.relative_to(REPO_ROOT)),
    "RLS_MODEL_CACHE": str(RLS_MODEL_CACHE.relative_to(REPO_ROOT)),
}
if pd is not None:
    display(pd.DataFrame([reproducibility]).T.rename(columns={0: "value"}))
else:
    for key, value in reproducibility.items():
        print(f"{key}: {value}")
"""
)


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "pygments_lexer": "ipython3",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=1))
print(f"Wrote {NOTEBOOK_PATH}")
