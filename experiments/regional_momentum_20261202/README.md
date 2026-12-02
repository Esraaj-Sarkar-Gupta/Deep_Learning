# Regional momentum-loss ablation on the paper-based airfoil PINN

This experiment preserves the 10-hidden-layer × 100-width Eulerian MB-PINN and two-segment TD+TL setup. It compares **uniform** and **wake-weighted momentum** objectives. It does not change to the 64-sensor pooled task: the unchanged paper observation artifact contains five coarsened bulk snapshots (18,802 spatial nodes each, 118 at the cropped inlet), with the same observed velocities and analytic wall information for both variants.

Completed measurements and decisions: [RESULTS.md](RESULTS.md). Rebuild that report and its figures with `python specialist-checkout/experiments/regional_momentum_20261202/summarize.py` from the project root after final scoring.

## Validation and reserved comparison

The original fitted interval contains five observed frames and 124 intermediate frames; those 124 are reserved for this ablation's final comparison. They were already scored in the earlier pilot, so they are **not an untouched external research test**. There are no additional unused export timestamps inside that interval.

We use actual **cycle-three frames 129–191**, excluding frame 128 because it is also the last observed bulk snapshot. Each of these 63 frames supplies two phase-equivalent validation views: query time `t−2T` for the first fitted segment, and `t−T` for the second, T=π/2 from y_b=.25 sin(4t). Physical truth remains the actual cycle-three field. This is a declared **periodic same-case validation assumption**, not extrapolation or independence across cycles. The two views are correlated and must not be counted as independent trajectories. Motion phases match analytically; small cycle-to-cycle flow differences remain.

Validation uses 8,192 geometry-selected common-hull nonsensor nodes, seed 99107, excluding the original 64 sensor IDs. The fixed sample is drawn without consulting error/velocity values. All timestamps, query times, node IDs and hashes are in [payload/protocol.json](payload/protocol.json). Training receives only [observations.npz](payload/observations.npz); the separate [validation.npz](payload/validation.npz) is accessed for monitoring/selection, never fitting. No final-target array is supplied to training. Final scoring uses all 297,229 common-hull prepared fluid nodes at the same reserved 124 timestamps for every compared method.

## Geometry-defined regions and gates

All coordinates are chord units in the fixed lab frame. Body semi-axes are .5 and .0625, with plunge y_b=.25 sin(4t).

![Geometry-defined momentum and blend gates](region_and_gate_map.png)

- **Upstream:** x<−.8, ahead of the leading edge −.5 with .3c clearance.
- **Near body:** |x|<.8 and |y−y_b(t)|<.4. The actual moving center determines this mask.
- **Wake:** x≥.8 and |y|≤.6. It begins .3c downstream of the trailing edge and covers the mean plunge path with the known motion envelope.
- **Other:** remaining common fluid nodes. This plus the three disjoint regions partitions the full scoring mask.

Regions require only geometry, time and prescribed motion, so they are available at inference. The existing prepared crop excludes the swept-solid strip; the closest moving-surface neighborhood is therefore absent from dense scoring. Wall training remains on the actual analytic moving surface.

The momentum gate rises smoothly from zero at x=.5 to one at x=.8 and tapers vertically from |y|=.6 to zero at .9. It is the product of quintic smoothsteps and is C2. Raw weights are `1+3*gate`, then divided by their **current collocation-batch mean**. The mean effective weight is one in every batch; “4×” refers to raw wake/background contrast, not a fourfold increase in total momentum-loss scale. Both x and y momentum residuals receive this weight. Continuity, bulk velocity, inlet, wall and pressure-gauge losses are unchanged.

The exact objective is:

```
L = Lbulk + Linlet + Lwall
    + .01 * mean(rc²)
    + .01 * mean(w * rx²) + .01 * mean(w * ry²)
    + .01 * Lgauge
```

For the control w=1. Physics equations, positive pressure-gradient sign, output scaling, instantaneous-fluid sampler and soft pressure gauge are inherited from the [paper reproduction](../mbpinn_paper_20261202/README.md). No viscosity, wall-motion or pressure convention is retuned here. There is no verified reference-pressure array.

All fixed numerical settings and source hashes are also recorded in [full_configuration.json](full_configuration.json).

## Matching, budget and predeclared decisions

Seed 20261202; Adam .001/.0005/.0001 over three equal stages per subnetwork; no weight decay; bulk batch 256 and inlet/wall/fluid batches 64. The two variants have identical batch sequences, wall markers, collocation points, observed targets, first-network initial weights and optimizer settings. Byte-level hashes of **every training batch** are compared after fitting. Each later network inherits its own preceding network's final parameters and resets Adam. Later initial weights legitimately differ after different preceding training objectives; forcing them equal would violate TD+TL. Local normalization buffers are retained for each segment.

Start at 4,800 total updates (2,400 per subnetwork) per variant. If either variant's last three validation checks have a log-score slope below −.005 per check, run both at 12,000 total updates (6,000 per subnetwork). The monitoring score is half the sum of squared near-body-u and wake-v relative L2 fractions. Validation checks occur every 400 updates of the second network. The larger run starts from the original seed so its second network inherits the final 6,000-update first network; continuing the old 2,400-update handoff would not preserve the intended lineage.

Final model states at the selected budget are compared; no test-selected checkpoint is used. The weighted variant qualifies only if validation **wake-v RMSE improves at least 1%**, and **near-body-u RMSE rises no more than 2%**, against the equal-budget uniform control. If qualified, repeat the matched comparison with seeds 20261203 and 20261204 at that budget. Replicates test robustness; they are not a hyperparameter search.

The upstream blend is also predeclared: test it only if interpolation wins upstream u and v on at least 80% of validation frame/view pairs and wins both aggregate upstream RMSEs. Its fixed quintic interpolation coefficient is one for x≤−1.2, zero for x≥−.8, and smoothly transitions between. No width or amplitude is tuned. Retain it only if it improves both upstream component RMSEs and does not worsen full-field v RMSE on validation. It is exactly identical to the selected PINN in the near-body and wake regions. Geometry-based support counts and actual field coverage are saved separately; blending does not enforce the PDE residual by construction.

## Regional references and information access

[validation_reference_map/](validation_reference_map/) scores the original 1,200-update paper M0/M2, interpolation, old 40k segmented PINN and replacement rank-16 sensor encoder on identical validation points. The three observation-matched methods are shown in the winner map. The other references are **not equal-information held-out controls**: the old PINN fitted cycle-three sensor readings, and the replacement encoder used dense historical fields, dense cycle-three checkpoint selection and 64 current clean sensors. Their advantages can motivate a component hypothesis but cannot establish a causal architectural benefit. Existing reference weights are never inserted into this matched ablation.

The component to investigate if the dense encoder consistently dominates is its spatial low-rank decoder, separately retrained under a matched observation budget. Its current rank-16 basis, learned from many dense snapshots, must not be borrowed as though it came from the five allowed bulk frames. No extra live-sensor input is introduced to the PINN/blend comparison.

## Execution and reproduction

CPU smoke tests passed gradient equivalence, mean-one weights, unchanged non-momentum objectives, finite gradients, solid exclusion and gate support checks. See [local_smoke/](local_smoke/) and the final [runs/smoke.json](runs/smoke.json). The saved architecture is a frozen source copy of the existing paper model, not a replacement encoder.

The first HPC attempt failed an overly strict bitwise GPU assertion before training. The assertion was changed to recorded float32 tolerances; a resubmitted RTX job was queued for about 40 minutes and was cancelled before training. H200 access was unavailable under the permitted QOS. **Reported runs use local CPU, four Torch threads per model.** The 12k variants execute as independent concurrent processes, with matching batches/initialization verified afterwards. This changes scheduling, not the objective or model budget. The interrupted serial 12k warmup and the endpoint-overlap development outputs are retained separately and excluded from model lineages and selection.

The remote data's arrays were verified identical to local arrays even though NPZ archive bytes differed. A dense validation-payload upload was initially rejected by automatic approval review; only code and index metadata were transferred, and no extra CFD fields were uploaded. The subsequent manually approved payload transfer was unnecessary. The local fallback has no outstanding data-transfer block.

From the project root, a clean serial reproduction into a new run directory is:

```powershell
python specialist-checkout/experiments/regional_momentum_20261202/train.py --payload specialist-checkout/experiments/regional_momentum_20261202/payload --out specialist-checkout/experiments/regional_momentum_20261202/runs_reproduction --device cpu
```

That command applies the frozen 4,800→12,000 extension rule automatically. The actual faster execution used the same 4,800 artifacts, then the following for 12,000:

```powershell
python specialist-checkout/experiments/regional_momentum_20261202/run_parallel.py --payload specialist-checkout/experiments/regional_momentum_20261202/payload --out specialist-checkout/experiments/regional_momentum_20261202/runs --budget 12000 --continue-existing
```

To run a fresh matched pair for a replication seed, use `run_parallel.py` with a new `--out`, the locked budget, and `--seed 20261203` or `20261204`. Each variant still uses four Torch threads. To reproduce selection and final evaluation of saved checkpoints without refitting:

```powershell
python specialist-checkout/experiments/regional_momentum_20261202/select_and_score.py select --run specialist-checkout/experiments/regional_momentum_20261202/runs --output-root specialist-checkout/experiments/regional_momentum_20261202/reproduction_scoring
python specialist-checkout/experiments/regional_momentum_20261202/select_and_score.py final --run specialist-checkout/experiments/regional_momentum_20261202/runs --output-root specialist-checkout/experiments/regional_momentum_20261202/reproduction_scoring
```

Output directories refuse existing scored artifacts. Input observations/case metadata and all earlier experiments are preserved. Code: [train.py](train.py), [regions.py](regions.py), [run_parallel.py](run_parallel.py), [evaluation.py](evaluation.py), [select_and_score.py](select_and_score.py). Optional site-specific Slurm files are [ablation.slurm](ablation.slurm) and [repeats.slurm](repeats.slurm); GPU tolerance changes have not subsequently been validated in a completed GPU run. [build_resident_payload.py](build_resident_payload.py) constructs the same arrays from already-resident data rather than requiring CFD export.

For a fresh HPC deployment, [hpc_code_only_final.tar.gz](hpc_code_only_final.tar.gz) contains current training code and **63-frame** index/time metadata, with no CFD field arrays. Extract into a new directory, run `build_resident_payload.py --data /absolute/path/to/the/existing/prepared.npz`, then submit the Slurm script from there. The older HPC smoke directory contains superseded 64-frame metadata and is not a reproduction of the completed local protocol.
