"""Build the concise evidence report from completed run artifacts."""
import csv,json
from pathlib import Path
import numpy as np
from run import HERE
from train import js,sha

def readrows(p):return list(csv.DictReader(p.open()))
def table(rows,columns):
    return '\n'.join(['|'+'|'.join(columns)+'|','|'+'|'.join(['---']*len(columns))+'|']+
        ['|'+'|'.join(str(row[c]) for c in columns)+'|' for row in rows])

def main():
    lock=json.loads((HERE/'selection_lock.json').read_text());root=HERE/'seed_20261202'
    selection=json.loads((root/'selection.json').read_text());smoke=json.loads((HERE/'smoke.json').read_text())
    validation=readrows(root/'validation/regional_metrics.csv');held=readrows(HERE/'final_comparison/regional_metrics.csv')
    vlookup={(r['method'],r['region']):r for r in validation}
    rows=[]
    for region in ['upstream','near_body','wake','transition','gate_core','full']:
        r=dict(region=region)
        for name in ['interpolation','uniform','gated']:
            a=vlookup[name,region];r[name]=f"{float(a['u_rmse']):.5f} / {float(a['v_rmse']):.5f}"
        rows.append(r)
    costs=json.loads((root/'validation/cost.json').read_text());matching=json.loads((root/'matching.json').read_text())
    summary=[]
    for seed in lock['seeds']:
        run=HERE/f'seed_{seed}';sel=json.loads((run/'selection.json').read_text());match=json.loads((run/'matching.json').read_text())
        summary.append(dict(seed=seed,passed=sel['passed'],wake_v_improvement_pct=100*sel['wake_v_improvement'],
            **{k+'_pct':100*v for k,v in sel['relative_guard_changes'].items()},parallel_seconds=match['seconds_parallel_pair']))
    js(HERE/'seed_summary.json',summary)
    checkpoint='gated' if lock['selected']=='gated' else 'uniform'
    winner='Retain the gated decoder.' if checkpoint=='gated' else 'Keep the uniform PINN; the gated decoder fails the predeclared validation guard.'
    scorelines=[]
    for name in ['uniform','gated']:
        h=json.loads((root/'budget_12000'/name/'validation_history.json').read_text())
        change=100*(h[-1]['wake_v_rmse']/h[-3]['wake_v_rmse']-1)
        scorelines.append(f'{name}: wake v validation RMSE changed {change:+.2f}% over the last three checks (updates {h[-3]["total_update"]} to {h[-1]["total_update"]}).')
    costrows=[]
    full_timing=json.loads((HERE/'final_comparison/full_inference_comparison.json').read_text())
    for name,c in costs.items():
        training=json.loads((root/'budget_12000'/name/'cost.json').read_text())
        costrows.append(dict(method=name,parameters_per_segment=c['params_per_segment'],parameters_total=c['total_parameters'],
            parameter_KiB=f"{c['float32_parameter_bytes']/1024:.2f}",checkpoint_KiB=f"{c['checkpoint_bytes']/1024:.2f}",
            training_seconds=f"{sum(t['seconds_including_validation'] for t in training):.1f}",
            inference_8192_ms=f"{c['median_seconds_8192_nodes']*1000:.2f}",
            full_field_seconds=f"{full_timing[name]['median_seconds']:.3f}"))
    heldrows=[dict(method=r['method'],region=r['region'],u_rmse=f"{float(r['u_rmse']):.5f}",v_rmse=f"{float(r['v_rmse']):.5f}",
        u_L2_pct=f"{float(r['u_l2_pct']):.3f}",v_L2_pct=f"{float(r['v_l2_pct']):.3f}") for r in held if r['region'] in ['upstream','near_body','wake','transition','full']]
    guardrows=[dict(measure='wake v improvement',change_pct=f"{selection['wake_v_improvement']*100:+.3f}",criterion='>= +1%')]+[
        dict(measure=k,change_pct=f'{100*v:+.3f}',criterion='<= +2% worsening') for k,v in selection['relative_guard_changes'].items()]
    drift=json.loads((root/'validation/base_drift.json').read_text())
    constraints=json.loads((root/'validation/constraints.json').read_text())['models']
    constraintrows=[]
    for name,a in constraints.items():
        constraintrows.append(dict(method=name,continuity_RMS=f"{a['residual_rms_c_mx_my'][0]:.5f}",
            wall_u_RMSE=f"{a['analytic_wall_rmse_uv'][0]:.5f}",wall_v_RMSE=f"{a['analytic_wall_rmse_uv'][1]:.5f}",
            join_u_RMS=f"{a['interface_jump_rmse_uvp'][0]:.5f}",join_v_RMS=f"{a['interface_jump_rmse_uvp'][1]:.5f}"))
    bodydrift='; '.join(f"segment {r['segment']}: u={r['near_body_base_change_rms'][0]:.5f}, v={r['near_body_base_change_rms'][1]:.5f}" for r in drift)
    text=f'''# Gated low-rank residual PINN: matched comparison

{winner}

## Validation decision

These are raw-velocity RMSE u / v on the fixed 63 cycle-three validation frames,
8,192 common-hull nodes, and two correlated phase-folded views. The task is
periodic same-case reconstruction. Decoder geometry, rank, initialization,
12,000-update budget, checkpoint rule and guard were fixed before these scores.

{table(rows,['region','interpolation','uniform','gated'])}

{table(guardrows,['measure','change_pct','criterion'])}

Conditional seed repeats: {lock['conditional_repeats']}. Seeds: {lock['seeds']}.
See [seed summary](./seed_summary.json) for every completed matched pair.

The direct correction is numerically exactly zero at every near-body validation
query in both segments, yet the jointly trained base changes relative to uniform.
RMS base changes there: {bodydrift}. Zero gate therefore does not guarantee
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
residual within {smoke['manufactured_residual_max_error']:.3g}; the actual trained-step
decoder agrees within {smoke['actual_decoder_residual_fd_max_error']:.3g}. Initial predictions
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
{matching['seconds_parallel_pair']:.1f} seconds; per-model times include periodic
validation and checkpoint writes, not just optimizer compute. Equal updates do
not imply equal runtime. Parameter storage below covers both segment networks.

{table(costrows,['method','parameters_per_segment','parameters_total','parameter_KiB','checkpoint_KiB','training_seconds','inference_8192_ms','full_field_seconds'])}

Full-field inference timings use the same 297,229-node grid, one warm-up and three
timed repetitions, four CPU threads and chunks of 8,192. Timing the rejected
candidate does not score it against reserved targets.

{' '.join(scorelines)} This is a bounded-budget result; it does not establish a
converged architecture ranking. [Loss curves](./seed_20261202/validation/loss_curves.png)
and [validation curves](./seed_20261202/validation/validation_curves.png) retain the trajectories.
Pressure residual, wall and interface diagnostics are in
[constraints](./seed_20261202/validation/constraints.json).

{table(constraintrows,['method','continuity_RMS','wall_u_RMSE','wall_v_RMSE','join_u_RMS','join_v_RMS'])}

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

{table(heldrows,['method','region','u_rmse','v_rmse','u_L2_pct','v_L2_pct'])}

See [selection lock](./selection_lock.json), [final metrics](./final_comparison/regional_metrics.csv)
and [completion/hash checks](./final_comparison/completion.json).

## Reproduce and reuse

Run the commands in [README](./README.md) from the repository root. Trained
primary checkpoints: [segment 0](./seed_20261202/budget_12000/{checkpoint}/segment0.pt)
and [segment 1](./seed_20261202/budget_12000/{checkpoint}/segment1.pt).
Rejected gated candidate: [segment 0](./seed_20261202/budget_12000/gated/segment0.pt)
and [segment 1](./seed_20261202/budget_12000/gated/segment1.pt), retained for inspection.
The saved checkpoints carry variant, segment bounds and full configuration;
[paper_load](./evaluation.py) rebuilds either architecture. Existing experiments
were preserved. The pooled encoder and dense-history references are not mixed
into this matched table.
'''
    (HERE/'RESULTS.md').write_text(text,encoding='utf-8')
    files=[p for p in HERE.glob('*.py')]+[HERE/'README.md',root/'config.json',HERE/'selection_lock.json']
    js(HERE/'source_manifest.json',{str(p.relative_to(HERE)):sha(p) for p in files})
    print(winner);print(table(guardrows,['measure','change_pct','criterion']))

if __name__=='__main__':main()
