# Time-Varying Third-Order System

This experiment compares one-step Koopman MPC against direct multi-step Koopman
MPC on the time-varying controlled system

```text
y''' + 3 y'' + 2 y' + (6 + sin(5t)) y
  = 5 u' + (5 + 2 cos(2.5t)) u.
```

The implementation uses the Markov form discussed in the design notes:

```text
x = [y, ydot, yddot, u]
v = du/dt
theta = 2.5 t
```

so that `v` is the MPC input and `u` is an augmented state (note that the roles of `u`, `v` are reversed compared to our paper). The phase satisfies
`theta_dot = 2.5`, with `sin(5t) = sin(2 theta)`.

More details about experiment parameters and training data can be found in `figures/d4_h1_ridge_sweep/H40_R1em2_base/EXPERIMENT_SUMMARY.md`.

The final-paper scripts use `../koopman_workflow.py` for the shared Koopman
identification and direct-MPC helper routines. TVS-specific code remains in this
folder for the D4/H1 dictionary, phase-lifted controls, simulator, case
definitions, and plotting.

## Dictionary Ladder

- `D0`: raw state `[y, ydot, yddot, u]` plus Fourier phase
  `[sin(theta), cos(theta), sin(2theta), cos(2theta)]`.
- `D1`: `D0 + sin(2theta) y + cos(theta) u`, the exact explicit
  time-state/input interactions in the continuous-time RHS.
- `D2`: `D1` plus modest quadratic/cubic state terms and pairwise state
  products.
- `D3`: raw state plus a total-degree Legendre state dictionary tensored with
  Fourier phase features.
- `D4` (actually used in our experiment): raw state, phase Fourier features, state multiplied by Fourier features.

## Running

```bash
python experiments/time_varying_system/run_experiment.py
```

The script writes model metrics to `results/`, plots controlled trajectories and
control magnitudes to `figures/`, and generates `results/report.md`.

For the curated final-paper D4/H1 study, use:

```bash
python run_d4_h1_ridge_sweep.py --horizon 40 --mpc-steps 500 --v-penalty 1e-2 --train-trajectories 900 --test-trajectories 240 --trajectory-buffer 60 --seed 47 --case-set base --ridge-values 1e-5,1e-4,1e-3,3e-3,5e-3,6e-3,7e-3,8e-3 --plot-case far_below_rest_phase2 --output-tag H40_R1em2_base
python run_d4_h1_paper_model_comparison.py --ridge 5e-3 --rls-max-iter 20 --output-tag H40_R1em2_base
```

The second command adds the paper-facing RLS and pruned multi-step comparison.
The pruned model is threshold-selected so at least one observable is removed
without materially degrading the held-out H-step prediction error.

## What is relevant?
The figures and results of interest that relate to our paper are in the folders `d4_h1_ridge_sweep` and `final_papers`. They are produced by `run_d4_h1_ridge_sweep.py` and `run_d4_h1_paper_model_comparison.py`.

The `d0_d3_baseline` and `phase_lifted_controls` record some of our earlier experiment designs and are included for completeness. They are produced by the other two `run_*.py` that are dependencies for the two `run_d4_h1_.py` files above. These results show that with respect to open-loop prediction error, the observable dictionary D4 is better than D1-D3, and lifted controls better than no-lift control.
