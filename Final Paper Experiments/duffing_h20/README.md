# Duffing H20 Final Experiment

Source: `duffing/`

This is the curated Duffing experiment bundle for the paper. It contains:

- `data/duffing_multistep.npz`
- active H20 outputs in `results/results_H20/`
- paper figures in `figures/results_H20/`
- `notebooks/duffing_experiment_implementation.ipynb`, the source notebook that includes observable generation, training data generation, fits the
  single-step, multi-step, pruned multi-step, and RLS models and runs the H20
  closed-loop MPC simulations

The notebook uses `../koopman_workflow.py` for the shared Koopman
identification and direct-MPC helper routines. Duffing-specific code remains in
the notebook for its dictionary, simulator, cached data, and plotting.

Use `../duffing_final_paper.ipynb` to regenerate the final paper plots.
