# Multi-step Koopman: research-code and asset audit

Audit date: 2026-12-02. Scientific website source: **arXiv:2601.11901v1**.

Repository: https://github.com/SOLARIS-JHU/Multi-step-Koopman

Pinned code revision: `760f873f9ccddacdf1e7d001dc3d1cf43a72df9b` (`Update README.md`, committed 2026-12-02 17:08:41 UTC). The local checkout's `git rev-parse HEAD` matches this revision. All code paths below are relative to that revision. This was a read-only source/cache audit, not an experimental rerun.

## Decision for the public website

Use **the original arXiv v1 figures and results**, not the repository's newly curated experiment figures, as evidence for the specified paper. The code is an implementation resource for the same research direction, but its current experiments are not an exact reproduction of v1. Link the repository and its experiment guide. Keep detailed version differences in this maintenance record.

The paper audit verified v1 numerical case studies as van der Pol and Duffing. In contrast, the current repository's `Final Paper Experiments/README.md` explicitly describes three final case studies: Duffing H20, six-actuator Allen–Cahn, and a time-varying third-order system. The directory name “Final Paper Experiments” does **not** establish that these assets appeared in arXiv v1 or in a verified journal/conference publication.

## Material source differences

| Item | Specified arXiv v1 | Current code revision | Website treatment |
|---|---|---|---|
| Authors | Liang Wu; Wallace Gian Yion Tan; Leqi Zhou; Richard D. Braatz; Jan Drgona | Root README BibTeX puts Wallace first, Liang last, and has malformed comma-separated `author` syntax | Use arXiv order and valid BibTeX; do not copy root citation |
| Venue | arXiv preprint, 2026 | README uses `@inproceedings` with no venue | Do not infer conference publication from BibTeX entry type |
| van der Pol | H20; 66 observables reduced to 25; original figures available in arXiv source | No tracked van der Pol experiment/figure found in current checkout | Use original arXiv figures |
| Duffing | Multi-step H50; single-step closed-loop baseline H10; 120 observables reduced to 13 | `MODEL_H = 20` for all current Duffing models; ridge/elastic-net configurations and RLS baseline in curated notebook | Do not combine current H20 curves with v1 H50/H10 captions or numerical claims |
| Allen–Cahn PDE | Not a numerical case study in v1 | Six actuators, H20, degree-3 dictionary, fixed control penalty 0.12 | Do not present as a v1 paper experiment |
| Time-varying system | Not a numerical case study in v1 | D4/H1 dictionary/control-lift experiment, H40 | Do not present as a v1 paper experiment |
| Elastic net and sparsity | Elastic-net/pruning addressed in v1 theory/Appendix C | Explicit elastic-net fitting and pruning routines in revised experiments | Algorithm topic is consistent; experiment-level settings/results still differ |

The v1 figures recovered by the independent paper audit are `vdp_mse_and_traj.pdf`, `vdp_closedloop2.pdf`, `duffing_log_mse.pdf`, `duffing_closedloop.pdf`, and `duffing_mpc_phase_portrait_with_separatrix.pdf`. They should be rendered without changing axes, legends, or units.

## Algorithm-to-code map

Shared implementation: `Final Paper Experiments/koopman_workflow.py`.

| Scientific/computational stage | Code symbol | Verified behavior |
|---|---|---|
| One-step baseline identification | `fit_row_edmdc` | Fits row-convention `z_next = z @ A + u @ B`, with optional ridge; unregularized solution uses a pseudoinverse of normal-equation statistics |
| Condense a one-step model | `condense_row_ab_to_direct_prediction` | Builds `E,F` using powers of transposed A and the decoder; output convention is `x_flat = z0 @ E.T + u_flat @ F.T` |
| Direct multi-step identification | `causal_multistep_from_normal_equations` | Fits each horizon block using the initial lifted state and only controls up to that prediction horizon; future-control entries of F remain zero |
| Ridge variant | `causal_multistep_ridge_from_normal_equations` | Supplies a ridge block solver to direct horizon identification |
| Direct prediction | `direct_predict_flat`, `direct_predict` | Computes the affine mapping from initial observables and the planned control sequence directly, without recursively applying A |
| RLS comparison | `paper_rls_normal_equations_from_rollout`, `fit_relaxed_shifted_rls` | Relaxed shifted-refit baseline with a fixed dictionary; metadata records stopping criterion and iterations |
| Receding-horizon optimization | `solve_direct_mpc_cvxpy` | Quadratic tracking/control cost, predicted state trajectory `E @ z0 + F @ u`, input box constraints; OSQP by default; accepts `optimal` or `optimal_inaccurate`; returns the first action |
| Alternative box-QP solver | `build_box_qp_matrices`, `solve_box_qp_fista` | Projected FISTA with finite iteration/tolerance stopping; do not imply exact numerical optimum from this routine |
| Feedback/warm start | `shifted_warm_start` and case-specific rollout functions | Shift a previous plan; simulate one applied action, observe the updated state, lift again, and solve the next finite-horizon problem |

This code supports describing **offline identification followed by online MPC optimization**, not a neural policy forward pass. The shared Duffing-style MPC routine only imposes input bounds; it does not enforce original nonlinear-system state constraints or establish a robust closed-loop safety guarantee. Predicted-state feasibility must not be promoted to true-system feasibility under model error.

### Duffing implementation detail

Source notebook: `Final Paper Experiments/duffing_h20/notebooks/duffing_experiment_implementation.ipynb`.

- `MODEL_H = 20`, `Ts = 0.025`, damping 0.2, linear stiffness −1, cubic stiffness 1.
- Degree-14 total-degree Legendre dictionary on `[−2,2]^2`, bias included.
- Training cache generation is configured for 2,000 trajectories, seed 7, 51 states/50 transitions, PRBS-like inputs with magnitude 1 and random dwell lengths.
- Selected direct model: `MULTISTEP_MODE = 'elastic_net'`, ridge coefficient `1e-3`, L1 coefficient `1e-2`.
- `fit_multistep_elastic_net` uses a convex quadratic data-fit term plus squared-parameter penalty and entrywise L1 on the E block, solving a causal block per horizon with OSQP. It accepts `optimal_inaccurate` as well as `optimal`.
- `prune_multistep` retains E columns with infinity norm above `1e-1` and keeps F unchanged. It does not retrain the retained model in that routine.
- RLS uses relaxation 0.005, max 200 iterations, tolerance `1e-3`; cached metadata reports `max_iterations`, not convergence.
- Closed loop: 2,000 steps, Q=P=identity, R=0.01, input in `[−1,1]`, initial state `[1,0]`, numerical RK4 plant.
- The displayed open-loop errors are computed on `X0,U,Y` loaded from the same cache used in fitting; no separate train/test split is established by this notebook. Do not call these cached errors held-out generalization evidence.

### Allen–Cahn implementation detail

Source guide: `Final Paper Experiments/allen_cahn_degree3_fixed_R012/README.md`.

- Six actuators of width 0.04, training trajectory horizon 30, prediction/MPC horizon 20. The differing h30/h20 filenames therefore describe different stages, not necessarily an error.
- Dictionary `[1,x,x**2,x**3]`, fixed R=0.12, representative `x0_index = 0`.
- Large training cache `allen_cahn_narrow_w004_h30_m6_train.npz` is omitted; cached models support the no-refit path. Dataset regeneration source is included.
- The final plotting notebook deliberately excludes NMPC and zero-control ablations. Some cached result tables contain a `true-model NMPC` row; its zero prediction-error values must not be read as a learned-model comparison or copied without context.

### Time-varying-system implementation detail

Source guide: `Final Paper Experiments/time_varying_system/README.md`; final notebook uses `results/d4_h1_ridge_sweep/H40_R1em2_rlsRidge20_elasticTau1em3/`.

- The continuous-time equation is third order with sinusoidal coefficients. The code augments state with physical input u and uses its derivative v as the MPC input; the guide explicitly says u/v roles are reversed relative to the manuscript notation.
- Selected case uses H40, 500 MPC steps, R=0.01, 900 training trajectories, 240 test trajectories, seed 47, six closed-loop initial-condition cases.
- Full dictionary has 45 observables; chosen pruned model retains 15 at threshold 0.02. Current final report records elastic-net L2=0.005 and L1=0.001.
- `paper_model_report.md` includes an overall 106.5-second runtime without a hardware/batch timing protocol. It should not be turned into an online solve-time/speedup claim.
- Exploratory `d0_d3_baseline` and `phase_lifted_controls` outputs are included alongside final outputs. They should not be silently merged into final-study comparisons.

## Released figure provenance and suitability

`Final Paper Experiments/paper_figures/README.md` identifies its consolidated assets as generated by the three top-level `*_final_paper.ipynb` notebooks. Every filename has a `new_` prefix. These are genuine released outputs but **not the selected v1 paper figures**.

| Released representative asset (relative to `Final Paper Experiments/paper_figures/`) | Generator and data | Suitable use |
|---|---|---|
| `duffing/new_duffing_open_loop_mse.pdf` | `duffing_final_paper.ipynb`; `duffing_h20/results/results_H20/` | Current-code H20 example only; preserve model names and log axis |
| `duffing/new_duffing_closedloop_state_control.pdf` | Same generator/cache | Current-code H20 closed-loop simulation only |
| `duffing/new_duffing_mpc_phase_portrait_with_separatrix.pdf` | Same generator/cache | Current-code phase portrait; filename similarity does not make it identical to arXiv original |
| `allen_cahn/new_narrow_w004_h20_m6_fixed_R0p12_x0_0_open_loop_prediction_error_by_horizon.jpg` | `allen_cahn_final_paper.ipynb`; corresponding cached prediction-error NPZ/CSV | Current-code PDE illustration only |
| `allen_cahn/new_narrow_w004_h20_m6_fixed_R0p12_x0_0_elastic_net_tau0p1_beta0p0001_MPC_spatiotemporal_summary.jpg` | Same generator; representative closed-loop rollout | Current-code numerical PDE experiment only, not physical experiment |
| `time_varying_system/new_time_varying_d4_h1_open_loop_mse.pdf` | `time_varying_system_final_paper.ipynb`; final H40 elastic-net cache above | Current-code held-out H40 test only |
| `time_varying_system/new_time_varying_d4_h1_closedloop_state_control.pdf` | Same generator/cache; selected representative trajectory | Current-code H40 closed-loop simulation only |

No fabricated plot or regenerated scientific result is needed for the website. Use arXiv original figure conversion scripts for reproducible web assets; distinguish rasterization from new experiment execution.

## Resources and notebook accessibility

Verified resources:

- [Research code](https://github.com/SOLARIS-JHU/Multi-step-Koopman)
- [Pinned experiment guide](https://github.com/SOLARIS-JHU/Multi-step-Koopman/blob/760f873f9ccddacdf1e7d001dc3d1cf43a72df9b/Final%20Paper%20Experiments/README.md)
- [Duffing plotting notebook](https://github.com/SOLARIS-JHU/Multi-step-Koopman/blob/760f873f9ccddacdf1e7d001dc3d1cf43a72df9b/Final%20Paper%20Experiments/duffing_final_paper.ipynb)
- [Allen–Cahn plotting notebook](https://github.com/SOLARIS-JHU/Multi-step-Koopman/blob/760f873f9ccddacdf1e7d001dc3d1cf43a72df9b/Final%20Paper%20Experiments/allen_cahn_final_paper.ipynb)
- [Time-varying-system plotting notebook](https://github.com/SOLARIS-JHU/Multi-step-Koopman/blob/760f873f9ccddacdf1e7d001dc3d1cf43a72df9b/Final%20Paper%20Experiments/time_varying_system_final_paper.ipynb)

The repository documents `python reproduce.py --case all` from `Final Paper Experiments/` to rebuild figures from released caches. `--full-simulation` also runs fitting/simulation and can be expensive. This command executes notebooks in place and therefore changes their execution outputs.

The notebooks are not self-contained Colab launchers: they expect the repository assets and a working directory within `Final Paper Experiments/`; their `find_final_root` also probes a legacy `experiments/final_paper_experiments` path. Opening a notebook alone from GitHub in Colab will not install or locate its companion assets. A possible standard Colab URL is `https://colab.research.google.com/github/SOLARIS-JHU/Multi-step-Koopman/blob/main/Final%20Paper%20Experiments/duffing_final_paper.ipynb`, but an actual runnable demonstration needs a clone/bootstrap cell or explicit setup instructions. No Colab execution was verified. Prefer the verified notebook/experiment links over advertising a one-click demo.

No tracked dependency lockfile, requirements file, or code license was found at the audited revision. Plotting code imports NumPy, Matplotlib, and pandas (SciPy optional in the Duffing plotting notebook); full simulations additionally use CVXPY/OSQP and case-specific dependencies. Do not invent a dependency version guarantee or license for the research code.

## Verification performed and limits

- Verified Git commit identity and read root/experiment guides, figure manifest, shared helper source, final plotting notebook configuration, Duffing implementation notebook, representative CSV/JSON/Markdown result summaries, and reproduction driver.
- Cross-checked experiment identity against the independent full-v1 paper audit.
- Did not rerun model fitting, simulation, timing experiments, or Colab. Cached values are author-released outputs, not independently reproduced results.
- Did not use the newer code results to revise the v1 paper's numerical claims.
- No research-code files or released experiment outputs were changed in this audit.
