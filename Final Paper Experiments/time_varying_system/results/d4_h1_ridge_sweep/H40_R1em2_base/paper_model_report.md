# D4 H1 Paper Model Comparison

- State observables: full D4 Fourier-state closure.
- Control lift: `[v, v*sin(theta), v*cos(theta)]`.
- Models: one-step ridge, paper-style no-ridge RLS, direct multi-step ridge, and pruned direct multi-step ridge.
- Ridge coefficient for ridge models: `0.005`.
- Horizon: `40`.
- MPC steps: `500`.
- Control penalty R: `0.01`.
- Runtime: `145.4` seconds.

## Model Dimensions

| model | observables kept | full observables | pruned | control dim | notes |
|---|---:|---:|---:|---:|---|
| one-step | 45 | 45 | 0 | 3 |  |
| RLS | 45 | 45 | 0 | 3 | gamma=0.005, iters=20, rho(A)=1.002 |
| multi-step ridge | 45 | 45 | 0 | 3 |  |
| pruned multi-step ridge | 16 | 45 | 29 | 3 | threshold=0.02 |

## Held-Out Open-Loop Prediction At H=40

| model | y RMSE | state RMSE | u RMSE |
|---|---:|---:|---:|
| one-step | 0.214653 | 0.291504 | 0.290809 |
| RLS | 0.0359353 | 0.0490213 | 0.0161245 |
| multi-step ridge | 0.0101956 | 0.027587 | 0.0223579 |
| pruned multi-step ridge | 0.0104301 | 0.0298343 | 0.0229217 |

## Closed-Loop Six-Case Summary

| model | cases | mean RMS y error | median RMS y error | mean final abs y error | mean abs v | max abs v |
|---|---:|---:|---:|---:|---:|---:|
| one-step | 6 | 0.587877 | 0.611784 | 0.604496 | 0.532193 | 3 |
| RLS | 6 | 0.186187 | 0.245835 | 0.00308982 | 0.382363 | 3 |
| multi-step ridge | 6 | 0.176902 | 0.235697 | 0.00771385 | 0.474637 | 3 |
| pruned multi-step ridge | 6 | 0.176857 | 0.235664 | 0.00762575 | 0.47562 | 3 |

## Pruning Selection

Selected threshold `0.02` kept `16` of `45` observables and pruned `29`. H-step y-RMSE changed from `0.0101956` to `0.0104301`.

Figure:

- `figures/d4_h1_ridge_sweep/H40_R1em2_base/paper_models_far_below_rest_phase2.png`

CSV outputs:

- `paper_model_closed_loop_metrics.csv`
- `paper_model_closed_loop_summary.csv`
- `paper_model_open_loop_prediction_metrics.csv`
- `paper_model_open_loop_final_horizon_summary.csv`
- `paper_model_metadata.csv`
- `paper_model_prune_scan.csv`
- `paper_model_figures.csv`
