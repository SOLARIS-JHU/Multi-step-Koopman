# D4 Phase-Lifted Control Experiment

- Dictionary/control set: `D4`
- State dictionary: Fourier-state closure up to harmonic 4
- Control penalty `R`: 0.01
- MPC/model horizon: 40
- Closed-loop steps/cases: 500 / 6

## Model Dimensions

| dictionary | control mode | model | observables | control channels per step | active observables |
|---|---|---|---:|---:|---:|
| D4 | constant-control | multi-step elastic-net | 45 | 1 | 43 |
| D4 | constant-control | multi-step ridge | 45 | 1 |  |
| D4 | constant-control | one-step | 45 | 1 |  |
| D4 | phase-lifted-control | multi-step elastic-net | 45 | 9 | 25 |
| D4 | phase-lifted-control | multi-step ridge | 45 | 9 |  |
| D4 | phase-lifted-control | one-step | 45 | 9 |  |

## Held-Out Open-Loop Prediction at Horizon 40

| dictionary | control mode | model | state RMSE | y RMSE | u RMSE |
|---|---|---|---:|---:|---:|
| D4 | constant-control | one-step | 0.0418251 | 0.00668991 | 0.00182966 |
| D4 | constant-control | multi-step ridge | 0.0392794 | 0.00643253 | 5.20153e-05 |
| D4 | constant-control | multi-step elastic-net | 0.0392294 | 0.00656303 | 5.01886e-05 |
| D4 | phase-lifted-control | one-step | 0.00153652 | 0.000522009 | 0.00183726 |
| D4 | phase-lifted-control | multi-step ridge | 6.32197e-05 | 2.19916e-05 | 5.24484e-05 |
| D4 | phase-lifted-control | multi-step elastic-net | 0.000967617 | 0.000919276 | 5.06748e-05 |

## Closed-Loop Summary

| dictionary | control mode | model | mean RMS y error | final | mean abs v | max abs v |
|---|---|---|---:|---:|---:|---:|
| D4 | constant-control | multi-step elastic-net | 0.235567 | 0.00722353 | 0.432383 | 3 |
| D4 | constant-control | multi-step ridge | 0.235447 | 0.00573364 | 0.42892 | 3 |
| D4 | constant-control | one-step | 0.235521 | 0.00516356 | 0.428168 | 3 |
| D4 | phase-lifted-control | multi-step elastic-net | 0.235705 | 0.00785196 | 0.431625 | 3 |
| D4 | phase-lifted-control | multi-step ridge | 0.235458 | 0.00613294 | 0.4285 | 3 |
| D4 | phase-lifted-control | one-step | 0.235542 | 0.005703 | 0.427701 | 3 |

## Plan-Conditioned Prediction at Horizon 40

| dictionary | control mode | model | y RMSE | optimism gap | predicted target MAE | true target MAE |
|---|---|---|---:|---:|---:|---:|
| D4 | constant-control | multi-step elastic-net | 0.00789031 | 0.00195276 | 0.0361372 | 0.03809 |
| D4 | constant-control | multi-step ridge | 0.00744576 | 0.00109766 | 0.0352765 | 0.0363742 |
| D4 | constant-control | one-step | 0.00823657 | 0.00101298 | 0.035282 | 0.036295 |
| D4 | phase-lifted-control | multi-step elastic-net | 0.00279107 | 0.00135074 | 0.0366984 | 0.0380492 |
| D4 | phase-lifted-control | multi-step ridge | 2.48749e-05 | 8.91391e-06 | 0.03587 | 0.0358789 |
| D4 | phase-lifted-control | one-step | 0.000832293 | 6.7868e-05 | 0.0358189 | 0.0358868 |

## Planned Control Distribution

| dictionary | control mode | model | mean abs v plan | max abs v plan | frac outside train amp | frac near bound | cost gap |
|---|---|---|---:|---:|---:|---:|---:|
| D4 | constant-control | multi-step elastic-net | 0.299266 | 3 | 0.0105 | 0.00326667 | 0.0071359 |
| D4 | constant-control | multi-step ridge | 0.298362 | 3 | 0.01055 | 0.00326667 | 0.00379867 |
| D4 | constant-control | one-step | 0.306347 | 3 | 0.00994167 | 0.00326667 | 3.70223e-05 |
| D4 | phase-lifted-control | multi-step elastic-net | 0.301703 | 3 | 0.009825 | 0.00331667 | 0.00285296 |
| D4 | phase-lifted-control | multi-step ridge | 0.300639 | 3 | 0.0102083 | 0.00333333 | -6.20021e-05 |
| D4 | phase-lifted-control | one-step | 0.299997 | 3 | 0.01015 | 0.00330833 | -0.00106451 |

## Terminal y Sensitivity to First v

| dictionary | control mode | model | learned mean | true mean | sensitivity RMSE |
|---|---|---|---:|---:|---:|
| D4 | constant-control | multi-step elastic-net | 0.0188762 | 0.0188344 | 0.00120487 |
| D4 | constant-control | multi-step ridge | 0.0189047 | 0.0188344 | 0.0012062 |
| D4 | constant-control | one-step | 0.0188691 | 0.0188344 | 0.00120465 |
| D4 | phase-lifted-control | multi-step elastic-net | 0.0188044 | 0.0188344 | 0.000205782 |
| D4 | phase-lifted-control | multi-step ridge | 0.0188387 | 0.0188344 | 4.57397e-06 |
| D4 | phase-lifted-control | one-step | 0.0188081 | 0.0188344 | 2.63727e-05 |

Figures are in `figures/phase_lifted_controls/`.
