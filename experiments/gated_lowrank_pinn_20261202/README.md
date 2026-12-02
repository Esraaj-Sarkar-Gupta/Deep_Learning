# Gated low-rank residual PINN: matched 12,000-update comparison

The tested software versions are in [environment.json](./environment.json).
The prescribed moving gate is illustrated in [gate_geometry.png](./gate_geometry.png).

This experiment preserves the original uniform M2 moving-boundary PINN (two
consecutive 10-hidden-layer, width-100 tanh networks, raw Eulerian inputs x,y,t,
outputs u,v,p). A fresh rank-16 continuous decoder adds only u,v corrections.
The base is trainable. No dense-trained encoder parameters, POD modes, extra
sensor frames, or reference pressure enter fitting.

## Gate and decoder

With chord c=1, body center y_b(t)=0.25 sin(4t), and trailing edge x_TE=0.5,

    g(x,y,t) = S((x-0.8)/0.4) [1-S((|y-y_b(t)|-0.6)/0.3)]
    S(z) = r^3(10-15r+6r^2), r=clip(z,0,1).

Thus g=0 at x<=0.8 and |y-y_b|>=0.9, rises downstream across x=0.8..1.2,
and has a vertical transition |y-y_b|=0.6..0.9. It is C2 and identically zero
in the existing upstream and near-body masks. Gate geometry was set before
training or inspecting the new validation errors. The transition scoring mask
is exactly 0<g<1, including both the axial and vertical ramps. The gate core
g=1 is also scored separately. These masks require only geometry and known motion.

A 2->32->32->32 tanh spatial network outputs 16 vector modes; its inputs are
affine-scaled x and body-relative y-y_b. A 3->32->16 tanh temporal network takes
local normalized time and sin(4t),cos(4t). The vector correction is the sum of
mode times coefficient, divided by sqrt(16), then multiplied by g. Only the
last temporal projection starts at zero, so the complete field initially
reproduces the uniform base exactly and can immediately learn. Spatial decoder
seed 71291 is separate from the recorded base/batch seed. This is a learned
continuous low-rank branch, not a borrowed dense POD basis or sensor encoder.

The complete model returns (u_base+g du, v_base+g dv, p_base). All fluid losses
differentiate that complete forward pass in raw x,y,t, including body motion,
segment normalization, the gate, both decoder branches, and trainable base.

## Matched training and observations

Reuse the immutable [prior payload](../regional_momentum_20261202/payload/),
including its hashes and exact frame/sample IDs. The observation task is the
paper reproduction's five bulk snapshots at frames 0,32,64,96,128, coarsened
4x along each grid direction (18,802 nodes), with 118 inlet sample nodes.
It is not the separate 64-sensor denoising/encoder benchmark. No new dense
history is supplied to the decoder. Velocities are in the same raw units as
the uniform PINN; c=U=1 and Re=300 as in the existing experiment. The original
case deck is unavailable; these inherited physical assumptions are unchanged.
The prepared export excludes a swept-body strip. Near-body field errors concern
the remaining common fluid nodes; analytic moving-wall errors are reported separately.

Each model receives 12,000 updates: 6,000 per subnetwork, learning rates
1e-3,5e-4,1e-4 for 2,000 steps each, fresh Adam per subnetwork. Each later
subnetwork inherits all final parameters of its own preceding subnetwork but
uses its new segment's normalization buffers. The first base initialization
is identical across variants. They receive byte-identical sequences of bulk,
inlet, wall, fluid, and pressure-gauge batches, checked by full-stream hashes.
Batch sizes are 256,64,64,64; physics times and segment boundaries are unchanged.
The momentum loss is uniform in both variants. Total loss is:

    bulk + inlet + wall + 0.01*(continuity + x_momentum + y_momentum) + 0.01*gauge.

Each velocity loss averages the sum of squared u,v errors per point. Continuity
is u_x+v_y; momentum is u_t+u u_x+v u_y+p_x-(u_xx+u_yy)/300 and its v analogue.
Pressure gauge is p(6,1.5,t)=0. The instantaneous inflated ellipse excludes solid
collocation, and actual moving ellipse markers enforce (u,v)=(0,cos(4t)).
Internal shared endpoints belong to the later subnetwork; final endpoint is closed.
Equal update budget is deliberately not equal wall time: decoder derivatives cost more.

## Validation, guard, and held-out comparison

Checkpoint rule: final weights at the fixed budget, no early stopping. Use the
existing 63 cycle-three frames 129..191 on the same fixed 8,192 common-hull nodes,
folded by known period pi/2 into each trained slab. Both correlated folded views
are aggregated by pointwise squared error. This is a periodic same-case validation
protocol, not temporal extrapolation. The observed endpoint frame 128 is excluded.

Predeclared acceptance: wake v RMSE must improve at least 1%; near-body u AND v
and transition-zone u AND v RMSE must each degrade no more than 2% relative to
that seed's uniform baseline. No tolerance is spent by changing region definitions
after seeing errors. If the first seed passes, repeat matched pairs with seeds
20261203 and 20261204, report every seed, and use the same guard on seed-mean RMSE
for the overall decision. If it fails, do not spend compute on seed repeats.

Only after locking validation decisions, score uniform and the retained gated
model (if any) against interpolation at the original 124 withheld timestamps on
all common-hull nodes. These timestamps were examined in earlier project work;
this remains a reserved same-case comparison, not an untouched external test.
Interpolation uses the identical five bulk frames, piecewise-linear spatial
triangulation followed by temporal linear interpolation. No new upstream blend
is tuned in this experiment.

## Commands (from repository root)

```powershell
python experiments/gated_lowrank_pinn_20261202/smoke.py
python experiments/gated_lowrank_pinn_20261202/run.py --seed 20261202
python experiments/gated_lowrank_pinn_20261202/score.py validation --seed 20261202
# Only if the predeclared first-seed guard passes:
python experiments/gated_lowrank_pinn_20261202/run.py --seed 20261203
python experiments/gated_lowrank_pinn_20261202/run.py --seed 20261204
# lock.py verifies matching checks and implements the conditional seed rule.
python experiments/gated_lowrank_pinn_20261202/lock.py
python experiments/gated_lowrank_pinn_20261202/score.py final
python experiments/gated_lowrank_pinn_20261202/report.py
```

Output directories are created exclusively; an existing run is never overwritten.
The initial smoke test verifies exact initial reproduction and zero direct
correction outside support after training; finite gradients in both branches;
an independent raw-coordinate finite-difference residual including nonzero gate
time derivatives; C2 ramp boundaries; solid exclusion; transfer; routing and reload.
See [smoke.json](./smoke.json). Rerunning this smoke replaces only its own test
checkpoint/results, never training runs. [setup_code.py](./setup_code.py) records
how unchanged batch/loss/loop helpers were vendored from the prior ablation.
