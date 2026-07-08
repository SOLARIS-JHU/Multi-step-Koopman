# D4 H1 Paper Model Comparison

- State observables: full D4 Fourier-state closure.
- Control lift: `[v, v*sin(theta), v*cos(theta)]`.
- Models: one-step, RLS, multi-step, and pruned multi-step.
- One-step L2 coefficient: `0.005`.
- Horizon: `40`.
- MPC steps: `500`.
- Control penalty R: `0.01`.
- Runtime: `274.6` seconds.

## Model Dimensions

| model | observables kept | full observables | pruned | control dim | notes |
|---|---:|---:|---:|---:|---|
| one-step | 45 | 45 | 0 | 3 | fit=ridge, l2=0.005 |
| RLS | 45 | 45 | 0 | 3 | gamma=0.005, ridge=0.005, iters=20, rho(A)=1.002 |
| multi-step | 45 | 45 | 0 | 3 | fit=elastic-net, l2=0.005, l1=0.001 |
| pruned multi-step | 15 | 45 | 30 | 3 | fit=elastic-net, l2=0.005, l1=0.001, threshold=0.02 |

## Held-Out Open-Loop Prediction At H=40

| model | y RMSE | state RMSE | u RMSE |
|---|---:|---:|---:|
| one-step | 0.214653 | 0.291504 | 0.290809 |
| RLS | 0.079919 | 0.203351 | 0.201936 |
| multi-step | 0.0109124 | 0.027767 | 0.0219058 |
| pruned multi-step | 0.011074 | 0.0293796 | 0.0220085 |

## Closed-Loop Six-Case Summary

| model | cases | mean RMS y error | median RMS y error | mean final abs y error | mean abs v | max abs v |
|---|---:|---:|---:|---:|---:|---:|
| one-step | 6 | 0.587877 | 0.611784 | 0.604496 | 0.532193 | 3 |
| RLS | 6 | 0.241183 | 0.284574 | 0.154581 | 0.290752 | 3 |
| multi-step | 6 | 0.177352 | 0.236051 | 0.0124279 | 0.489133 | 3 |
| pruned multi-step | 6 | 0.177349 | 0.236049 | 0.0124655 | 0.488949 | 3 |

## Pruning Selection

Selected threshold `0.02` kept `15` of `45` observables and pruned `30`. H-step y-RMSE changed from `0.0109124` to `0.011074`.

Figure:

- `figures/d4_h1_ridge_sweep/H40_R1em2_rlsRidge20_elasticTau1em3/paper_models_far_below_rest_phase2.png`

CSV outputs:

- `paper_model_closed_loop_metrics.csv`
- `paper_model_closed_loop_summary.csv`
- `paper_model_open_loop_prediction_metrics.csv`
- `paper_model_open_loop_final_horizon_summary.csv`
- `paper_model_metadata.csv`
- `paper_model_prune_scan.csv`
- `paper_model_figures.csv`
