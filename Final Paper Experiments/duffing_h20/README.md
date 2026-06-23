# Duffing H20 Final Experiment

Source: `duffing/`

This is the curated Duffing experiment bundle for the paper. It contains:

- `data/duffing_multistep.npz`
- active H20 outputs in `results/results_H20/`
- paper figures in `figures/results_H20/`
- `notebooks/duffing_rls_comparison.ipynb`, the source notebook that fits the
  single-step, multi-step, pruned multi-step, and RLS models and runs the H20
  closed-loop MPC simulations
- `notebooks/plotting_duffing_results.ipynb`, the source plotting notebook used
  before the final-paper styling pass

Use `../duffing_final_paper.ipynb` to regenerate the final paper plots.

The old archived comparison directory
`duffing/results/results_H20/old_multistep_results_before_ridge_1e-3/` was not
copied into this final bundle.
