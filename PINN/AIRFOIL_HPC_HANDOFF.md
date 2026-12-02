# 300_1pt0 airfoil experiments

## What the jobs measure

1. **Matched benchmark.** Train a plain PINN for 40,000 steps and a segmented PINN for four consecutive blocks of 10,000 steps with weight transfer and an Adam reset at each boundary. Both use the same network width, seed, batch sizes, loss weights, 64 fixed velocity sensors and total optimizer steps. This tests the segmented training procedure as a package. The earlier cylinder overnight comparison used 10,000 plain and 40,000 segmented steps, so its observed advantage was not a controlled estimate of segmentation alone.
2. **Vertical velocity at three probes.** Evaluate both trained PINNs and interpolation at the closest available nonsensor grid points to `(0.57, 0)`, `(1.5, 0)` and `(4, 0)` in chord units. These are fixed lab-frame positions just aft of the trailing edge, in the near wake and downstream. The ranking and probe assessment apply to this one case and one sensor layout. Only sensor velocities enter the training loss. The held-out sites can be used as unlabeled PDE collocation points, and all saved timestamps have sensor measurements. This tests spatial reconstruction over the observed time range.

Preparation reads the original `Spatial_files` members directly from the ZIP and verifies the 257 indices. It keeps `x/c ∈ [-1.5, 6]` and `y/c ∈ [-1.5, 1.5]` and excludes the swept ellipse with 0.02 chord added to each semi-axis. The ellipse dimensions and motion come from the two scripts inside the archive. The snapshot interval is 0.0246 simulation time units. The first and last saved times are 36.2112 and 42.5088. Time is computed from the solver index and the documented step of 0.0002. Only the `x y u v` columns are used. The PINNs still infer pressure through the residual and the benchmark scores velocity only.

The baseline uses spatial linear interpolation from the 64 sensors independently at each timestamp, with nearest-sensor fallback outside their convex hull. The baseline does not impose an obstruction constraint on the triangulation. Every method uses the same target points and times. The metric weights each grid node equally, so finer parts of the nonuniform grid contribute more per unit area. In-hull and out-of-hull scores make the effect of the fallback visible. The result gives a comparison for this case and seed. The three earlier airfoil checkpoints are not needed for these jobs.

## Transfer and submit

Transfer this handoff, `airfoil.py`, `train.py`, `configs/airfoil_matched.json` and the two `scripts/airfoil_*.slurm` files, preserving their layout in one cluster directory. Transfer `300_1pt0.zip` separately using private storage. Budget about 0.7 GB for the prepared velocity crop in addition to the archive and checkpoints. Use Python 3.10+ with NumPy, Matplotlib and a CUDA-capable PyTorch installation appropriate to the cluster. Confirm the Reynolds number from the solver setup before submission. The archive name suggests 300, but the archive has no explicit Reynolds metadata, so the job requires the number as an input.

Run from the cluster directory with the transferred scripts. Replace the cluster paths, account, partitions and `CONFIRMED_NUMBER` below. Adapt the GPU request and module setup to your cluster.

```bash
export PYTHON=/absolute/path/to/environment/bin/python
export ARCHIVE=/absolute/private/path/to/300_1pt0.zip
export AIRFOIL_RE=CONFIRMED_NUMBER
export RUN_DIR="$PWD/runs/airfoil_matched"
export DATA_PATH="$RUN_DIR/prepared.npz"

benchmark_job=$(sbatch --parsable --account=ACCOUNT --partition=GPU_PARTITION \
  --gres=gpu:1 --export=ALL scripts/airfoil_benchmark.slurm)
benchmark_job=${benchmark_job%%;*}
sbatch --account=ACCOUNT --partition=CPU_PARTITION \
  --dependency=afterok:"$benchmark_job" --export=ALL scripts/airfoil_probes.slurm
```

The GPU job prepares the data once, trains both models and scores all three methods. The CPU probe job loads both completed checkpoints. If the benchmark times out, resubmit with the same inputs and run directory to resume from the most recent checkpoint. Submit a new probe job with the new benchmark dependency and cancel any old probe job still waiting on the failed job. Do not run two benchmark jobs in the same run directory. Use a fresh run directory for a changed dataset, configuration or Reynolds number. The 12-hour GPU walltime is a starting request and has not been tested on the cluster.

## Read the results

- **`benchmark.csv`** — compare plain, segmented and interpolation in the `all` rows for both `u` and `v`. Lower is better. Relative L2 is `100 × sqrt(sum((prediction − truth)²) / sum(truth²))` across the same points and all 257 frames. A lower segmented error indicates an advantage on this airfoil at matched budget. Compare each PINN directly with interpolation for each component.
- **`sensor_map.png`** — shows the three probes, the 64 sensors, the nearest sensor to each probe, and the airfoil at both plunge extremes.
- **`probe_v.png` and `probe_series.csv`** — overlay all predictions and CFD truth at each held-out position.
- **`probe_metrics.csv`** — gives signed peaks, peak-speed ratios, prediction at the true peak, and peak time differences over the full trace and each complete period-length window starting at the first snapshot. A peak-speed ratio below one indicates attenuation of the absolute peak. Positive correlation lag means prediction trails truth. Inspect the trace when correlation is weak or the best lag is at the search limit (one quarter plunge period). A shift in the `v` waveform can indicate mistimed passage. The probe trace alone does not identify a specific vortex. Compare nearest and mean three-sensor distances with the errors to see whether they track local sensor spacing. Three probes cannot establish that spacing caused the errors.

The local baseline and smoke commands can also be run on CPU. Use separate run directories for smoke and production so the checkpoints do not mix.

```bash
"$PYTHON" airfoil.py benchmark --data "$DATA_PATH" --run runs/airfoil_smoke --smoke
"$PYTHON" airfoil.py probes --data "$DATA_PATH" --run runs/airfoil_smoke
```
