# Final Paper Experiments

This top-level folder is the publication bundle for the three final case
studies:

- `time_varying_system/`: D4/H1 time-varying-system case study.
- `allen_cahn_degree3_fixed_R012/`: six-actuator Allen-Cahn PDE case study.
- `duffing_h20/`: Duffing oscillator H20 case study.
- `paper_figures/`: consolidated final figures used by the paper.

The cached `results/`, `data/`, and `figures/` files are included so the paper
plots can be rebuilt without repeating long simulations. The simulation and
model-identification sources are included beside each case study so the cached
data are reproducible.

## Open the Plotting Notebooks in Google Colab

Use a standard CPU runtime and choose **Runtime → Run all**. The setup cell
loads the repository's included cached results; these notebooks rebuild the
plots without rerunning the full simulations.

| Notebook | Google Colab |
| --- | --- |
| Duffing | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SOLARIS-JHU/Multi-step-Koopman/blob/main/Final%20Paper%20Experiments/duffing_final_paper.ipynb) |
| Allen–Cahn | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SOLARIS-JHU/Multi-step-Koopman/blob/main/Final%20Paper%20Experiments/allen_cahn_final_paper.ipynb) |
| Time-varying system | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SOLARIS-JHU/Multi-step-Koopman/blob/main/Final%20Paper%20Experiments/time_varying_system_final_paper.ipynb) |

## Shared Workflow Helpers

The common Koopman identification and direct-MPC algebra is centralized in
`koopman_workflow.py`. Duffing, TVS, and Allen-Cahn still keep their own
dictionaries, simulators, data generation, and plotting code, but they call this
shared helper module for the common workflow pieces: row-convention EDMDc,
one-step `A/B` condensation into direct `E/F`, causal direct multi-step fitting,
paper-style shifted-refit RLS, direct open-loop prediction, and box-QP MPC
utilities.

## Reproduce Final Figures

From this folder, regenerate the paper figures from the included simulation
outputs:

```bash
python reproduce.py --case all
```

Run a single case with one of:

```bash
python reproduce.py --case tvs
python reproduce.py --case allen-cahn
python reproduce.py --case duffing
```

## Rerun Simulations

To rerun the simulation/model-identification stage before rebuilding figures:

```bash
python reproduce.py --case tvs --full-simulation
python reproduce.py --case allen-cahn --full-simulation
python reproduce.py --case duffing --full-simulation
```

`--case all --full-simulation` is supported, but it can take a long time. The
Allen-Cahn run regenerates the large training cache in
`allen_cahn_degree3_fixed_R012/data/` before executing the full fixed-R
simulation notebook.

## Source Mapping

- Shared Koopman workflow helpers:
  `koopman_workflow.py`.
- TVS full simulation:
  `time_varying_system/run_d4_h1_ridge_sweep.py` and
  `time_varying_system/run_d4_h1_paper_model_comparison.py`.
- TVS final figures:
  `time_varying_system_final_paper.ipynb`.
- Allen-Cahn full simulation:
  `allen_cahn_degree3_fixed_R012/src/generate_dataset.py` and
  `allen_cahn_degree3_fixed_R012/notebooks/allen_cahn_narrow_long_horizon_m6_fixed_R012.ipynb`.
- Allen-Cahn final figures:
  `allen_cahn_final_paper.ipynb`.
- Duffing full simulation:
  `duffing_h20/notebooks/duffing_experiment_implementation.ipynb`.
- Duffing final figures:
  `duffing_final_paper.ipynb`.
