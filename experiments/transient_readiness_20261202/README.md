# Transient readiness audit — 2026-12-02

## Decision and six answers

1. **The previous pooled pilot was not a PINN.** Its only explicit fit objective was mean squared error against noisy masked sensor velocities. AdamW additionally applied weight decay 0.0001. No incompressibility, momentum, vorticity, wall or dense reconstruction loss was active. See [fit_pool](../sensor_denoising_20261202/experiment.py), especially lines 59–79 (loss at line 69), [configuration](../sensor_denoising_20261202/results/config.json), [model](../sensor_denoising_20261202/model.py), [checkpoint](../sensor_denoising_20261202/results/pooled.pt), and [completed report](../sensor_denoising_20261202/README.md). Other repository trainers implement physics losses, but that does not change this pilot's objective.
2. **No suitable transient dense-field benchmark was found in the inspected data.** Both datasets have startup force histories, but their dense velocity exports cover late, highly repeatable windows. Force histories cannot replace spatial reference velocities for a startup reconstruction experiment. No new transient training or physics comparison was run.
3. **Useful live-sensor reconstruction is not established.** On the existing airfoil same-case benchmark, pooled hidden-sensor relative L2 was 15.89% u / 71.95% v versus sensor-only phase 0.85% / 1.49% and masked ridge 5.93% / 17.99%. Pooled field errors were 33.15% / 115.85% versus phase-interpolation 28.23% / 83.20%. Wrong-frame degradation establishes input sensitivity, not useful accuracy. This does not prove live sensors lack information; it shows this bounded architecture/training run did not exploit it sufficiently.
4. **Physics benefit is unknown.** There was no matched physics-trained pooled model. It would be incorrect to infer a benefit from separate PINN results. A new unsteady physics variant remains blocked by the missing transient fields and unverified solver units/boundary metadata, plus the conditional time-derivative issue below.
5. **The split does not test unseen trajectories or events.** Airfoil cycles 1–2 / 3 / 4 are contiguous windows from one established periodic trajectory; previous cycle-four inspection informed project choices. Cylinder has one late shedding window, not independent realizations. Neither is an untouched transient generalization test.
6. **Acquire independent nonperiodic trajectories before architecture ablations.** Follow the [simulation/export specification](SIMULATION_SPEC.md). Do not prioritize attention or a temporal window on the strength of the current results.

## Available data and evidence

| Candidate | Dense data | Motion / variables | Transient assessment and restrictions |
|---|---|---|---|
| Re 100 fixed cylinder | 201 snapshots, t=400–420, dt=0.1; full raw 82,872 nodes; prepared crop 43,855 nodes, 97.50 MB | Stationary radius-0.5 cylinder; prepared x,y,u,v,p | Late periodic shedding, about 3.30 periods. No early dense export found. Solver nondimensionalization requires confirmation; raw header second number 1e6 must not be treated as a validated velocity scale. |
| Re 300 plunging ellipse | 257 snapshots, t=36.2112–42.5088, dt=0.0246; prepared 300,084 nodes, 619.38 MB | Semi-axes 0.5 and 0.0625; y_body=0.25 sin(4t), x_body=0; lab-frame u,v in prepared data | About four established plunge cycles. No changed conditions or startup fields found. Instantaneous trailing edge=(0.5,0.25 sin(4t)); prescribed wall translation v=cos(4t). Pressure is not available in the prepared archive and the extra raw scalar has not been verified as pressure. |
| Cylinder reaction history | 4,222 records, t=0.0001–500.03315 | Reported force/torque columns | Contains startup growth, but no corresponding startup field targets. Force normalization is unverified. |
| Airfoil force history | 260,000 records, t=0.0002–52 | Two reported force columns | Contains startup load impulse, but the dense field exports start much later. Force normalization is unverified. |
| Body-augmented airfoil export | 257 files with the same original step indices 181056–212544 | Adds body position columns | A conversion of the same trajectory, not an independent run. Original and converted copies reside in the 3.47 GB archive. |
| Temporal interpolation predictions, smoke subsets, synthetic fixture | Derived/subsampled predictions or manufactured tensors | Same source windows or synthetic data | Not additional CFD trajectories; synthetic tensors are suitable only for implementation checks. Some clone data entries are Git LFS pointers. |

Local sources: project-root `Data/fixed_cylinder_atRe100`, `Data/prepared/cylinder_crop.npz`, `Data/Re100_fixe00.reactions`, `300_1pt0.zip`, `PINN/runs/airfoil_local/prepared.npz`, and existing `cylinder_eda/metrics.json`. Paths in this paragraph are relative to the project root, immediately above the checkout. The original raw cylinder file is 1.166 GB. Copies in run directories do not provide additional independent conditions.

Read-only HPC inventory of the user's non-hidden project folders to depth five found the same cylinder crop and airfoil archive/prepared run under `cylinder-pinn` and `airfoil-match-20261202`; no additional loose dat/h5/hdf5/vtu/vtk/cgns fields appeared in that scope. This is not a claim about inaccessible directories, other users, or an account-wide simulation archive.

![Available loads and late dense windows](availability.png)

[Computed audit statistics](audit_results.json) use 4,096 fixed randomly selected crop nodes, seed 20261202. One-period temporal linear interpolation gives descriptive recurrence relative L2:

| Window | Period used | u / v relative L2 | u / v RMSE |
|---|---:|---:|---:|
| Cylinder | 6.0663989749, existing EDA estimate | 0.03173% / 0.16359% | 0.0002448 / 0.0004207 |
| Airfoil | pi/2, prescribed motion | 0.12332% / 0.31174% | 0.001391 / 0.001455 |

Aggregate L2 = 100 sqrt(sum(error²)/sum(reference²)); RMSE = sqrt(mean(error²)), separately for u and v over overlapping frames and sampled nodes. Cylinder uses 140 recurrence frames, airfoil 193. These retrospective diagnostics use the available window; they are **not** held-out model scores or a fitted baseline for a future experiment. Interpolation error and small deviations from exact periodicity remain. Together with the load histories and late export times, they support treating these windows as established periodic flow rather than a defensible nonperiodic event. The probe traces show actual nearest-node coordinates recorded in the JSON. Equal node weights are used, not cell-area weights.

## What remains usable

Preserve the existing 64 sensor IDs, crop/moving-region definitions and later-cycle protocol for regression checks on the old case. Current data can test masking, noise handling, interpolation coverage, token permutation invariance, hidden-target leakage, cached inference, and periodic same-case spatial reconstruction. The completed pilot already records shared masks/noise, clean RMSE and L2, regional errors, draw/time variability and controls. Its clean training-sensor standard deviations calibrated the synthetic 5% noise; actual training/selection used noisy sensor readings only. Historical dense-supervised encoder and dense phase lookup remain separate references.

New physics code can be tested on analytic/manufactured solutions without claiming a CFD improvement. Spatial divergence and stationary-wall penalties can be checked once units and masks are verified. For an unsteady sensor-conditioned decoder f(x,t,z(t)), differentiating query time while holding sensor context z fixed computes partial f/partial t at fixed context. The realized trajectory derivative also includes (partial f/partial z)(dz/dt). Freezing context prevents accidental differentiation through observations but does not automatically make that partial derivative the physical unsteady derivative. Validate a context-anchored local-time representation or the required chain term before claiming a Navier–Stokes momentum/vorticity loss. No such loss was silently added here.

## Reproduce this audit

From the project root, with Python, NumPy and Matplotlib installed:

```powershell
python specialist-checkout/experiments/transient_readiness_20261202/audit.py
```

The command reads existing sources and writes only this directory's JSON and figure. It does not train, change checkpoints, or access the network. It ran successfully in 7.87 seconds locally; the saved figure was visually inspected. No GPU/Slurm job was submitted. The audit has no selected checkpoint because no new model was trained. Existing pilot reproduction/evaluation commands remain in its linked report; rerunning them would create a separate periodic experiment and is unnecessary for this stop-condition audit.
