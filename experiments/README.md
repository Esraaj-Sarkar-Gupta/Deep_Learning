# Experiment index

These folders preserve local airfoil investigations and their saved results. Each folder contains its own scripts, configurations and, where available, a README, metrics, figures and checkpoints. Dates in folder names identify the experiment snapshot, not necessarily the training date.

- `gated_lowrank_pinn_20261202/`: gated low-rank PINN and validation.
- `mbpinn_paper_20261202/`: moving-boundary PINN paper investigation.
- `pooled_physics_20261202/`: pooled physics experiments.
- `rank22_vs_local6_20261202/`: global rank-22 versus local rank-6 comparison.
- `regional_momentum_20261202/`: regional momentum experiments.
- `sensor_denoising_20261202/`: sensor denoising experiments.
- `te_sensor_corrector_20261202/`: trailing-edge sensor correction.
- `transient_readiness_20261202/`: transient-data readiness audit and simulation specification.

The raw in-house solver archive and large prepared airfoil arrays remain local and are excluded by `.gitignore`. Some experiments refer to those data or to machine-specific paths; consult their individual documentation before rerunning. Saved outputs are experimental results, not guarantees of performance on unseen cases.
