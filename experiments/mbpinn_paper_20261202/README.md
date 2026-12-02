# Moving-boundary PINN reproduction on our periodic airfoil

This experiment implements M0 and M2 TD+TL for **temporal reconstruction from spatial bulk snapshots**, separately from the earlier 48-visible-sensor pooled experiment. It is a first bounded architecture/formulation comparison, not a reproduction of published numerical accuracy.

## Source check

Sources: [requested preprint](https://arxiv.org/pdf/2503.15679), Sections 2.3–2.4 and 4.2, Figures 2 and 4, Tables 5–6; [earlier moving-boundary paper](https://arxiv.org/pdf/2306.13395), Sections 2.2–2.4 and 3.2. Both PDFs were downloaded and diagrams visually inspected. The earlier PDF has image-only pages; relevant pages were rendered and read visually.

| Paper setting | Implemented setting | Evidence or assumption |
|---|---|---|
| Eulerian x,y,t → u,v,p | Same three channels and outputs | Main Fig. 2; earlier Fig. 3 and Eqs. 7–10 |
| Moving surface and fluid partition | Analytic surface, wall targets, instantaneous fluid rejection | Main Section 2.3; body pose is not an input channel |
| 10 hidden layers, width 100 | 10 tanh layers, linear output; 91,603 parameters | Width/depth verified; tanh/Xavier are documented defaults |
| Coordinate normalization unspecified in inspected sources | Affine raw x,y,t → [-1,1]; unscaled output velocities/pressure | Default; derivatives retain all scale factors |
| TD+TL transfers final weights | Two local-time subnetworks; fresh Adam; final parameter transfer | Section 2.4.2; local time normalization is an implementation choice |
| Two cycles, half-period observations | Five nearest exported frames; one-cycle segments | Section 4.2; timestamp deviations below |
| Three Adam stages | Rates 1e-3, 5e-4, 1e-4 | Section 2.4; full preset 500k updates/stage/network |

Published reference values, **not our measurements**: Table 5 vertical-velocity rRMSE is 104.96% interpolation, 11.07% M0 and 8.29% M2 TD+TL for the 10×100 networks. Table 6 pressure rRMSE is 21.74% M0 and 20.19% M2. The paper's periodic parameters are Re=500, k=2π, h=0.16; ours are different.

## Our case and physical assumptions

The existing user-confirmed case is Re=300. Prepared data agrees; the raw archive does not independently encode Reynolds number. Archive converter/plot scripts establish ellipse semi-axes a=0.5, b=0.0625, fixed lab coordinates and velocities, and y_b(t)=0.25 sin(4t), x_b=0. Thus k=4, h=0.25, T=2π/4=π/2, and wall translation is u_b=0, v_b=cos(4t). The raw far-upstream boundary is verified to contain u=1,v=0. Unit chord, unit freestream and the supplied reduced-frequency definition give the consistent nondimensional convention x/c,y/c,t U∞/c,u/U∞,v/U∞ and ν*=1/300. **The original solver input deck is unavailable:** this is a case-metadata-consistent run, not independent verification of that missing deck. The analytic no-slip surface follows the cited moving-rigid-body formulation; nearby IBM grid values are not exact wall markers and are not used as wall targets.

At the truncated crop inlet we use actual observed boundary velocities from the same five bulk snapshots. We do not apply the far-upstream constant velocity at this near-field cut. No withheld boundary snapshots enter fitting. Upper/lower/outlet velocity targets are not added. A few points at (6,1.5,t) supply only a pressure-gauge constraint, not measured pressure or velocity information.

The raw fifth scalar is unidentified and excluded. There is **no verified pressure-reference array**, so pressure error and solver pressure-sign alignment are unavailable. The output p is defined as physical nondimensional pressure p/(rho U∞²). Its gauge is a soft constraint p(6,1.5,t)=0. Pressure is inferred solely from velocity and physics; it is not claimed accurately recovered without reference validation.

## Implemented equations and losses

For fixed Eulerian coordinates:

```
rc = ux + vy
rx = ut + u ux + v uy + px - (uxx + uyy)/300
ry = vt + u vx + v vy + py - (vxx + vyy)/300
```

The positive pressure gradients follow the governing momentum equation with -∇p on its right-hand side. The preprint's printed residual Eqs. 11–12 instead contain negative pressure gradients, inconsistent with that governing equation. We deliberately follow the governing equation, not that printed sign. A double-precision Taylor–Green solution tests continuity and both momentum equations to near machine precision. This verifies the implemented convention; it does not identify the sign of the unknown raw scalar.

The loss is `Lbulk + Linlet + Lwall + 0.01*(Lcontinuity + Lmx + Lmy) + 0.01*Lgauge`. Each velocity loss averages the **sum** of squared u/v errors per point. Residual terms each average squared scalar residuals. These fixed weights are explicit pilot defaults, not asserted paper-optimal settings. No pressure supervision, backward-compatible loss or intersegment continuity penalty is added. A different wall or physics weight is a future ablation, not tuned against this evaluation.

The input contains only raw x,y,t. The network's internal affine normalization stays in the derivative graph, so time derivatives are physical Eulerian partial derivatives, not derivatives of a normalized independent time. There is no frozen sensor latent. Body pose is used for sampling and boundary targets, not as an independent input. A separate analytic test differentiates y_b(t) through its t dependence to catch a detached-motion implementation should it be extended later. The momentum formulation matches the existing [Eulerian residual](../../../PINN/train.py); the network and observation protocol are newly implemented rather than reusing the separate velocity-only vorticity trainer.

Fluid residuals are evaluated outside the **instantaneous** ellipse, inflated by 0.01 on each semi-axis to avoid IBM cut-cell contamination. Uniform points are rejected until a full batch is obtained. Wall loss uses the **uninflated actual** moving ellipse. Sampling uses training-interval time grids only. Bulk and scoring nodes retain the original prepared crop and its more conservative swept-solid exclusion; we do not invent unavailable velocities in that excluded near-body strip.

## Frozen observation and evaluation task

Frames 0,32,64,96,128 have times 36.2112,36.9984,37.7856,38.5728,39.3600. Actual half-cycle spacing is 0.7872, or 0.501147 of the prescribed period. The total span is 2.0046 cycles. Each exported frame is used once in the global observation set; frame 64 is the shared endpoint used by both local segment fits. No synthetic duplicate end snapshot is manufactured. This makes the local initial plunge phases differ slightly (about 0.0144 rad), rather than pretending exact phase alignment. Cycle four is not used in this experiment; the first sample just beyond the exact second-cycle end is included only to bracket temporal interpolation without extrapolation.

The observation grid is coarsened by retaining every fourth unique x and every fourth unique y coordinate of the existing crop. There is no vorticity-cutoff undersampling in this pilot, a documented sampling deviation. The same five observed arrays supervise M0 and M2 and supply interpolation. Physics has 81 equally spaced collocation time levels over the selected interval, approximately 0.025T apart, with independent random spatial minibatches. All spatial node IDs, inlet IDs, observed and withheld frame IDs/timestamps, phases, and the predeclared figure rule are saved in [manifest.json](pilot/manifest.json) and [samples.npz](pilot/samples.npz). The fitting code reads only [observations.npz](pilot/observations.npz); no withheld values enter optimization, sampling choices or checkpoint selection.

The main test comprises **124 intermediate exported timestamps**. All methods use the same prepared fluid nodes inside the coarse observation grid's convex hull, with equal node weights. Temporal interpolation first performs linear Delaunay spatial interpolation of each coarse observed frame to the scoring grid, then linear time interpolation between bracketing observed times. No withheld velocities enter either operation. Queries outside the shared convex hull are excluded for all methods, with coverage reported. This avoids giving interpolation a full-resolution observed field that the PINNs did not receive.

Near body: |x|<0.8 and |y−y_b(t)|<0.4, within the common mask. Wake: 0.8≤x<3 and |y|<0.6. The prepared swept exclusion still limits the closest surface neighborhood. The fixed figure is frame 16 (t=36.6048), chosen as the nearest withheld frame to the first observation-gap midpoint before looking at errors. Velocity predictions use identical color limits; error plots share a second limit equal to the maximum of the three method-wise 99th absolute-error percentiles. Missing swept-body points are masked, not interpolated through for display.

Relative L2 is `100 sqrt(sum(error²)/sum(reference²))` separately for u and v across all common points and withheld frames. RMSE is `sqrt(mean(error²))`. The earlier paper identifies rRMSE with relative L2 (Section 3.1, p.21); we report this global ratio and also the arithmetic mean of snapshot-wise ratios, avoiding an unsupported claim about unpublished aggregation details. Near-zero component norms are interpreted with the accompanying absolute RMSE. Exact interface jumps and errors at adjacent withheld frames 63/65 are separate from the main aggregate. No pressure error is fabricated.

## Budget, checkpoints and commands

Primary pilot: seed 20261202, CPU with four Torch threads, float32 training, bulk batch 256, inlet/wall batches 64 each, fluid batch 64. M0 gets **1,200 updates**, M2 gets **600 per network**, for **1,200 total each**. Each network divides its own budget into three equal learning-rate stages. Adam has default betas/epsilon and no weight decay. M2 transfers trainable parameters only; local time-normalization bounds are replaced for each segment. Segment routing assigns an internal shared endpoint to the later segment, and includes the final endpoint in the last segment. All final segment checkpoints are retained. Selection is always final weights at the declared budget, never a withheld-field optimum.

The `paper` preset interprets the stated schedule per network: M0 1.5M updates, M2 1.5M **each** (3M total), each network having three 500k stages. This is **not** matched total compute. The `matched-full` preset gives M0 1.5M and M2 750k each, with local stages of 250k for M2, preserving equal total updates. Do not confuse per-network budget with an equal-total comparison. The bounded pilot is matched by updates and batch sizes; measured wall times are reported because identical update count does not guarantee identical seconds.

From the project root:

```powershell
# Repeat the full pilot into a fresh directory (refuses an existing one)
python specialist-checkout/experiments/mbpinn_paper_20261202/experiment.py run --preset pilot --out specialist-checkout/experiments/mbpinn_paper_20261202/pilot_reproduction
# Evaluate saved checkpoints without fitting
python specialist-checkout/experiments/mbpinn_paper_20261202/experiment.py evaluate --out specialist-checkout/experiments/mbpinn_paper_20261202/pilot
# Original schedule per network; use measured compute estimates before running
python specialist-checkout/experiments/mbpinn_paper_20261202/experiment.py run --preset paper --device cuda --out specialist-checkout/experiments/mbpinn_paper_20261202/full_per_network
# Equal-total full-budget comparison
python specialist-checkout/experiments/mbpinn_paper_20261202/experiment.py run --preset matched-full --device cuda --out specialist-checkout/experiments/mbpinn_paper_20261202/full_matched
```

Optional `--data` and `--archive` override paths for a cluster copy. Python, NumPy, PyTorch and Matplotlib suffice; no SciPy is required. Evaluation regenerates only evaluation artifacts, preserving checkpoints. Sources: [model.py](model.py), [experiment.py](experiment.py). The existing project supports Slurm; [train.slurm](train.slurm) supplies a fresh-output GPU job. Export `EXPERIMENT_DIR`, `AIRFOIL_PREPARED`, `ARCHIVE`, `RUN_DIR`, optional `PYTHON` and `PRESET`; submit with the site's account/partition options. No full-budget or Slurm job has been submitted. Full training currently saves final segment checkpoints, not resumable optimizer states; provision enough wall time or add resumable periodic checkpointing before a large production allocation.

Machine-readable physical evidence/assumptions: [case_verification.json](pilot/case_verification.json). Tests, step timings and memory: [smoke.json](pilot/smoke.json). Memory is whole-process peak resident memory (including Python and data preparation), not an isolated network footprint. Loss curves and measured comparison follow in [RESULTS.md](RESULTS.md).

Extended sign-reversal and independent solid-exclusion checks are saved in [verification_extended/smoke.json](verification_extended/smoke.json). Current code/data hashes are in [source_provenance.json](pilot/source_provenance.json).
