# D4 H1-Control Ridge Sweep

- State observables: full D4 Fourier-state closure.
- Control lift: `[v, v*sin(theta), v*cos(theta)]`.
- Models: one-step ridge and direct multi-step ridge.
- Ridge values now included: `1e-05, 0.0001, 0.001, 0.003, 0.005, 0.006, 0.007, 0.008`.
- Horizon: `40`.
- MPC steps: `500`.
- Control penalty R: `0.01`.
- Training trajectories: `900`.

## Closed-Loop Six-Case Summary

| ridge | wins | one-step RMSE | multi-step RMSE | delta multi-one | one final | multi final | y disagreement | v RMSE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e-05 | 5/6 | 0.186786 | 0.186739 | -4.74393e-05 | 0.0025431 | 0.00272864 | 0.000794251 | 0.00137377 |
| 0.0001 | 6/6 | 0.186915 | 0.186291 | -0.000624005 | 0.00782501 | 0.00286455 | 0.00727684 | 0.0130765 |
| 0.001 | 6/6 | 0.190657 | 0.182802 | -0.00785502 | 0.0344408 | 0.0036439 | 0.0340947 | 0.112749 |
| 0.003 | 6/6 | 0.230326 | 0.178764 | -0.0515621 | 0.0921827 | 0.00452477 | 0.126588 | 0.324816 |
| 0.005 | 6/6 | 0.587877 | 0.176902 | -0.410975 | 0.604496 | 0.00771385 | 0.555476 | 0.578267 |
| 0.006 | 6/6 | 1.36312 | 0.176344 | -1.18677 | 2.18046 | 0.00901246 | 1.35314 | 0.960884 |
| 0.007 | 6/6 | 3.16104 | 0.17593 | -2.9851 | 6.83235 | 0.0101087 | 3.15004 | 1.54122 |
| 0.008 | 6/6 | 8.57616 | 0.175615 | -8.40054 | 17.2325 | 0.0110058 | 8.56753 | 2.44108 |

## Held-Out Open-Loop Prediction At H=40

| ridge | one-step y RMSE | multi-step y RMSE | one-step state RMSE | multi-step state RMSE |
|---:|---:|---:|---:|---:|
| 1e-05 | 0.00061135 | 0.000307901 | 0.00584978 | 0.00545757 |
| 0.0001 | 0.00510313 | 0.00037045 | 0.0156049 | 0.0054914 |
| 0.001 | 0.0453325 | 0.00216325 | 0.110512 | 0.00815634 |
| 0.003 | 0.132553 | 0.0062718 | 0.220801 | 0.0179938 |
| 0.005 | 0.214653 | 0.0101956 | 0.291504 | 0.027587 |
| 0.006 | 0.251623 | 0.0120981 | 0.321641 | 0.0320806 |
| 0.007 | 0.285699 | 0.013966 | 0.349507 | 0.0363745 |
| 0.008 | 0.31699 | 0.0158025 | 0.375429 | 0.0404793 |

## Figures

| ridge | case | figure |
|---:|---|---|
| 1e-05 | far_below_rest_phase2 | `figures/d4_h1_ridge_sweep/H40_R1em2_base/ridge_1e-05_far_below_rest_phase2.png` |
| 0.0001 | far_below_rest_phase2 | `figures/d4_h1_ridge_sweep/H40_R1em2_base/ridge_0p0001_far_below_rest_phase2.png` |
| 0.001 | far_below_rest_phase2 | `figures/d4_h1_ridge_sweep/H40_R1em2_base/ridge_0p001_far_below_rest_phase2.png` |
| 0.003 | far_below_rest_phase2 | `figures/d4_h1_ridge_sweep/H40_R1em2_base/ridge_0p003_far_below_rest_phase2.png` |
| 0.005 | far_below_rest_phase2 | `figures/d4_h1_ridge_sweep/H40_R1em2_base/ridge_0p005_far_below_rest_phase2.png` |
| 0.006 | far_below_rest_phase2 | `figures/d4_h1_ridge_sweep/H40_R1em2_base/ridge_0p006_far_below_rest_phase2.png` |
| 0.007 | far_below_rest_phase2 | `figures/d4_h1_ridge_sweep/H40_R1em2_base/ridge_0p007_far_below_rest_phase2.png` |
| 0.008 | far_below_rest_phase2 | `figures/d4_h1_ridge_sweep/H40_R1em2_base/ridge_0p008_far_below_rest_phase2.png` |

CSV outputs:

- `closed_loop_metrics.csv`
- `closed_loop_pairwise.csv`
- `closed_loop_summary_by_ridge.csv`
- `open_loop_prediction_metrics.csv`
- `open_loop_final_horizon_summary.csv`
- `figures.csv`
