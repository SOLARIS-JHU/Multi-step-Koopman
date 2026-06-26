# Time-Varying System Experiment Report

- `dt`: 0.02
- training trajectories: 900
- test trajectories: 240
- trajectory steps: 100
- model/MPC horizon: 40
- closed-loop steps: 500
- control penalty `R`: 0.01
- ridge beta: 1e-05
- elastic-net beta/tau: 1e-05 / 0.0002

## Observable Counts

| dictionary | model | observable dim | active elastic-net observables |
|---|---:|---:|---:|
| D0 | multi-step elastic-net | 9 | 9 |
| D1 | multi-step elastic-net | 11 | 11 |
| D2 | multi-step elastic-net | 25 | 25 |
| D3 | multi-step elastic-net | 180 | 175 |

## Prediction RMSE at Horizon 40

| dictionary | model | state RMSE | y RMSE | u RMSE |
|---|---|---:|---:|---:|
| D0 | one-step | 0.0883568 | 0.0271768 | 0.00180568 |
| D0 | multi-step ridge | 0.0873815 | 0.0271499 | 5.02291e-05 |
| D0 | multi-step elastic-net | 0.0873884 | 0.0271582 | 5.01804e-05 |
| D1 | one-step | 0.122501 | 0.0221506 | 0.00182338 |
| D1 | multi-step ridge | 0.0774264 | 0.0179631 | 5.03045e-05 |
| D1 | multi-step elastic-net | 0.0774319 | 0.017989 | 5.01559e-05 |
| D2 | one-step | 0.122316 | 0.0222638 | 0.00268209 |
| D2 | multi-step ridge | 0.0782792 | 0.0181248 | 6.10565e-05 |
| D2 | multi-step elastic-net | 0.0782703 | 0.0181009 | 6.02931e-05 |
| D3 | one-step | 0.0463848 | 0.00808663 | 0.0129876 |
| D3 | multi-step ridge | 0.0399308 | 0.00650879 | 0.000555498 |
| D3 | multi-step elastic-net | 0.0398231 | 0.00677649 | 0.000938763 |

## Closed-Loop Summary

| dictionary | model | mean RMS y error | mean final | mean abs v | mean abs u |
|---|---|---:|---:|---:|---:|
| D0 | multi-step elastic-net | 0.239805 | 0.0369254 | 0.468263 | 1.04421 |
| D0 | multi-step ridge | 0.239782 | 0.0368707 | 0.467856 | 1.04422 |
| D0 | one-step | 0.239644 | 0.0360421 | 0.466366 | 1.04485 |
| D1 | multi-step elastic-net | 0.235574 | 0.00413024 | 0.447857 | 1.05003 |
| D1 | multi-step ridge | 0.235377 | 0.00243994 | 0.448089 | 1.05055 |
| D1 | one-step | 0.23532 | 0.00253332 | 0.44826 | 1.04969 |
| D2 | multi-step elastic-net | 0.23547 | 0.00350687 | 0.447902 | 1.05013 |
| D2 | multi-step ridge | 0.235324 | 0.00343018 | 0.449824 | 1.05251 |
| D2 | one-step | 0.235514 | 0.0039248 | 0.44481 | 1.04689 |
| D3 | multi-step elastic-net | 0.235465 | 0.0123898 | 0.443064 | 1.05213 |
| D3 | multi-step ridge | 0.235686 | 0.00687165 | 0.42815 | 1.04696 |
| D3 | one-step | 0.236886 | 0.0108763 | 0.420772 | 1.03809 |

## Plots

Controlled trajectory plots are in `figures/d0_d3_baseline/*_controlled_trajectory_case0.png`.
