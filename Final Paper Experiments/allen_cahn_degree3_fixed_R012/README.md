# Allen-Cahn Degree-3 Fixed-R0.12 Final Experiment

Source:
`allen_cahn/experiments/allen_cahn_narrow_long_horizon_m6/notebooks/allen_cahn_narrow_long_horizon_m6_fixed_R012.ipynb`

This is the paper-facing six-actuator narrow/long-horizon Allen-Cahn PDE
experiment with:

- `n_controls = 6`
- `actuator_width = 0.04`
- training horizon `30`
- MPC/model horizon `H = 20`
- fixed control penalty `R_SCALE = 0.12`
- evaluation initial condition `x0_index = 0`
- degree-3 lift `psi_x = [1, x, x**2, x**3]`

## Included

- source helpers in `src/`
- `src/make_paper_notebook.py`, the source generator for the full simulation
  notebook
- `notebooks/allen_cahn_narrow_long_horizon_m6_fixed_R012.ipynb`, the executed
  simulation notebook used to produce the cached degree-3 fixed-`R=0.12`
  rollouts and diagnostics
- small evaluation initial-condition cache in `data/`
- fixed-`R0p12` result tables and rollout archives in `results/`
- model caches used by the fixed-R notebook in `results/`
- fixed-`R0p12` paper figures in `figures/`

The generated notebook uses `../koopman_workflow.py` for the shared Koopman
identification and direct-MPC helper routines. Allen-Cahn-specific code remains
in this folder for the PDE integrator, actuator profiles, degree-3 dictionary,
data layout, NMPC baseline, and plotting.

Use `../allen_cahn_final_paper.ipynb` to regenerate the final paper plots.

## Omitted

The large training cache
`allen_cahn_narrow_w004_h30_m6_train.npz` is not duplicated in this folder. The
notebook can use the included cached models when `REFIT_MODELS = False`. Copy or
regenerate the training cache only when refitting is needed.

Degree-4, degree-5, NMPC, and zero-control exploratory outputs are also omitted
from this finalized degree-3 experiment bundle.

The final notebook reads from this local experiment folder when launched from
anywhere inside `final_paper_experiments/`.
