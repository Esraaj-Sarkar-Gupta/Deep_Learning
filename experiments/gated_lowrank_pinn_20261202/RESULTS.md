# Gated low-rank residual PINN: matched comparison

Keep the uniform PINN; the gated decoder fails the predeclared validation guard.

## Validation decision

These are raw-velocity RMSE u / v on the fixed 63 cycle-three validation frames,
8,192 common-hull nodes, and two correlated phase-folded views. The task is
periodic same-case reconstruction. Decoder geometry, rank, initialization,
12,000-update budget, checkpoint rule and guard were fixed before these scores.

|region|interpolation|uniform|gated|
|---|---|---|---|
|upstream|0.02950 / 0.03302|0.04877 / 0.03808|0.04047 / 0.03633|
|near_body|0.38533 / 0.56254|0.27796 / 0.26293|0.29814 / 0.28140|
|wake|0.30766 / 0.52752|0.16692 / 0.24322|0.17053 / 0.25641|
|transition|0.27658 / 0.39993|0.15252 / 0.15104|0.14256 / 0.14387|
|gate_core|0.27284 / 0.51363|0.14596 / 0.25917|0.16213 / 0.28208|
|full|0.23559 / 0.37692|0.15021 / 0.17689|0.15722 / 0.18638|

|measure|change_pct|criterion|
|---|---|---|
|wake v improvement|-5.424|>= +1%|
|near_body_u|+7.259|<= +2% worsening|
|near_body_v|+7.022|<= +2% worsening|
|transition_u|-6.530|<= +2% worsening|
|transition_v|-4.749|<= +2% worsening|

Conditional seed repeats: not run because primary validation guard failed. Seeds: [20261202].
See [seed summary](./seed_summary.json) for every completed matched pair.

The direct correction is numerically exactly zero at every near-body validation
query in both segments, yet the jointly trained base changes relative to uniform.
RMS base changes there: segment 0: u=0.07783, v=0.08968; segment 1: u=0.07256, v=0.08481. Zero gate therefore does not guarantee
unchanged near-body reconstruction. The guard uses combined-field errors.

![Validation error map](./seed_20261202/validation/gain_loss_map.png)

The map uses the predeclared first validation frame, first folded view, rather
than selecting a visually favorable frame. Positive blue in the gain panels
means the gated model has lower absolute error than uniform. Error panels share
scales per velocity component; only the displayed color limits are percentile-clipped.
All metrics use unclipped errors. The complete regional relative L2 and per-frame
tables are in [validation metrics](./seed_20261202/validation/regional_metrics.csv)
and [frame metrics](./seed_20261202/validation/frame_metrics.csv).

## Matched inputs, architecture and physical verification

Uniform retains two 10x100 tanh PINNs with raw x,y,t inputs and u,v,p outputs.
The new branch learns 16 continuous spatial vector modes and temporal coefficients,
with a zero-initialized coefficient projection. It has no borrowed dense encoder
weights or POD basis. The base is trainable in both candidates, beginning at
identical base initialization. All later parameters transfer from that candidate's
own preceding segment; local time bounds change. Internal endpoints route later.

Both methods fit exactly the same five coarsened bulk snapshots (frames
0,32,64,96,128; 18,802 spatial nodes), sampled inlet velocities, moving wall,
and fluid collocation. This is the paper observation task, **not the 64-sensor
encoder task**. The continuous decoder adds architecture, not extra velocity
history. The observations and validation hashes, sample settings and equations
are recorded in [configuration](./seed_20261202/config.json) and [README](./README.md).
All generated batches match byte-for-byte; initial base parameters match exactly.

The moving gate is zero at x<=0.8 or |y-0.25sin(4t)|>=0.9; axial ramp 0.8..1.2,
vertical taper 0.6..0.9. Transition means 0<gate<1, including both ramps. Body,
upstream and wake masks are unchanged from the preceding experiment. Continuity
and nonlinear momentum use the **combined** velocity and base pressure. Raw-coordinate
automatic differentiation includes scaling, motion, gate and decoder; it does
not add base and correction residuals separately. Physics and gauge weights
remain 0.01, all momentum points uniformly weighted. No reference pressure is available.

Independent manufactured-field finite differences agree with the combined
residual within 8.32e-08; the actual trained-step
decoder agrees within 3.59e-10. Initial predictions
and base gradients agree exactly; zero correction outside support remains exact
after training; gate C2 boundaries, finite gradients in both decoder branches,
solid exclusion, checkpoint reload, transfer and routing pass [smoke tests](./smoke.json).
The inherited Re=300, c=U=1 and motion assumptions are documented; no unavailable
solver deck or pressure reference is implied to have been recovered.
The prepared export excludes a swept-body strip, so near-body field scores cover
available common fluid nodes; wall-marker errors are separate analytic checks.

## Cost and training behavior

Both candidates receive 12,000 optimizer updates: 6,000 per segment, with 2,000
steps at each learning rate 1e-3,5e-4,1e-4. Final weights are selected. The first
base/batch seed is 20261202; the independent decoder initialization seed is 71291.
CPU runs use four threads per model, concurrently. Parallel pair elapsed
1746.1 seconds; per-model times include periodic
validation and checkpoint writes, not just optimizer compute. Equal updates do
not imply equal runtime. Parameter storage below covers both segment networks.

|method|parameters_per_segment|parameters_total|parameter_KiB|checkpoint_KiB|training_seconds|inference_8192_ms|full_field_seconds|
|---|---|---|---|---|---|---|---|
|uniform|91603|183206|715.65|733.99|706.9|37.05|1.528|
|gated|94467|188934|738.02|763.33|1727.8|50.06|1.961|

Full-field inference timings use the same 297,229-node grid, one warm-up and three
timed repetitions, four CPU threads and chunks of 8,192. Timing the rejected
candidate does not score it against reserved targets.

uniform: wake v validation RMSE changed -2.57% over the last three checks (updates 11200 to 12000). gated: wake v validation RMSE changed -0.68% over the last three checks (updates 11200 to 12000). This is a bounded-budget result; it does not establish a
converged architecture ranking. [Loss curves](./seed_20261202/validation/loss_curves.png)
and [validation curves](./seed_20261202/validation/validation_curves.png) retain the trajectories.
Pressure residual, wall and interface diagnostics are in
[constraints](./seed_20261202/validation/constraints.json).

|method|continuity_RMS|wall_u_RMSE|wall_v_RMSE|join_u_RMS|join_v_RMS|
|---|---|---|---|---|---|
|uniform|0.34281|0.01403|0.01985|0.03907|0.05231|
|gated|0.37780|0.01263|0.01880|0.04318|0.07548|

The analytic wall error is distinct from the near-body fluid-field error. Join
values measure the disagreement of the two segment networks at their shared
endpoint, not CFD error. These diagnostics do not change the locked selection.

## Reserved intermediate-time comparison

The validation choice and checkpoint hashes were locked before reading these
124 target frames. All methods use the same 297,229 common-hull fluid nodes and
identical observed fields. Only uniform and the retained variant, if any, enter
this selected comparison. Interpolation is piecewise linear in space, then time.
These timestamps were inspected earlier in this project: this is a reserved
same-case benchmark, not an untouched external test or a new flow trajectory.

|method|region|u_rmse|v_rmse|u_L2_pct|v_L2_pct|
|---|---|---|---|---|---|
|interpolation|full|0.23539|0.37548|20.755|78.246|
|interpolation|upstream|0.03038|0.03401|3.062|34.861|
|interpolation|near_body|0.37737|0.55475|33.615|98.472|
|interpolation|wake|0.31332|0.53271|24.729|75.670|
|interpolation|transition|0.27727|0.40027|24.291|71.558|
|uniform|full|0.15142|0.17635|13.351|36.750|
|uniform|upstream|0.04898|0.03930|4.936|40.283|
|uniform|near_body|0.27978|0.26821|24.922|47.608|
|uniform|wake|0.16997|0.24151|13.415|34.306|
|uniform|transition|0.15404|0.15037|13.496|26.882|

See [selection lock](./selection_lock.json), [final metrics](./final_comparison/regional_metrics.csv)
and [completion/hash checks](./final_comparison/completion.json).

## Reproduce and reuse

Run the commands in [README](./README.md) from the repository root. Trained
primary checkpoints: [segment 0](./seed_20261202/budget_12000/uniform/segment0.pt)
and [segment 1](./seed_20261202/budget_12000/uniform/segment1.pt).
Rejected gated candidate: [segment 0](./seed_20261202/budget_12000/gated/segment0.pt)
and [segment 1](./seed_20261202/budget_12000/gated/segment1.pt), retained for inspection.
The saved checkpoints carry variant, segment bounds and full configuration;
[paper_load](./evaluation.py) rebuilds either architecture. Existing experiments
were preserved. The pooled encoder and dense-history references are not mixed
into this matched table.
