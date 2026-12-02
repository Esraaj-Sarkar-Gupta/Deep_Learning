"""Build the comparison report from locked final scores, without selection."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run import HERE,OLD

out=HERE/'results'
rows=list(csv.DictReader((out/'metrics.csv').open()))
old=list(csv.DictReader((OLD/'results/metrics.csv').open()))
def pair(task,method,region,key='relative_l2_pct',source=rows):
    return [float(next(r for r in source if r['task']==task and r['method']==method and r['region']==region and r['coverage']=='all' and r['component']==c)[key]) for c in 'uv']
def fmt(a):return ' / '.join(f'{v:.4f}' for v in a)
table=['| Model | Hidden RMSE u / v | Hidden L2 % u / v | Field RMSE u / v | Field L2 % u / v |','|---|---:|---:|---:|---:|']
for m in ['data_only','physics']:
    table.append(f"| {m} | {fmt(pair('hidden',m,'all_hidden','rmse'))} | {fmt(pair('hidden',m,'all_hidden'))} | {fmt(pair('field',m,'full_field','rmse'))} | {fmt(pair('field',m,'full_field'))} |")
for m in ['sensor_phase','spatial','training_mean']:
    table.append(f"| {m} (previous matched reference) | {fmt(pair('hidden',m,'all_hidden','rmse',old))} | {fmt(pair('hidden',m,'all_hidden',source=old))} | {fmt(pair('field',m,'full_field','rmse',old))} | {fmt(pair('field',m,'full_field',source=old))} |")
regional=['| Region | Data-only L2 % u / v | Continuity L2 % u / v | Data-only RMSE u / v | Continuity RMSE u / v |','|---|---:|---:|---:|---:|']
for r in ['trailing_edge','near_wake']:
    regional.append(f"| {r} | {fmt(pair('field','data_only',r))} | {fmt(pair('field','physics',r))} | {fmt(pair('field','data_only',r,'rmse'))} | {fmt(pair('field','physics',r,'rmse'))} |")
physical=json.loads((out/'physical_consistency.json').read_text());cost=json.loads((out/'training_cost.json').read_text());timing=json.loads((out/'inference_time.json').read_text())
protocol=json.loads((out/'protocol.json').read_text())
assert protocol['control_vs_original_max_parameter_delta']==0
for task,region in [('hidden','all_hidden'),('field','full_field')]:
    assert np.allclose(pair(task,'data_only',region),pair(task,'pooled',region,source=old),atol=1e-6)
divgain=100*(1-physical['physics']['divergence_rms']/physical['data_only']['divergence_rms'])
summary={'divergence_reduction_percent':divgain,'control_identical_to_original':True,'models':{}}
for m in ['data_only','physics']:
    summary['models'][m]={}
    for task,region in [('hidden','all_hidden'),('field','full_field')]:
        rmse=pair(task,m,region,'rmse');wrong=pair(task,m+'_wrong',region,'rmse')
        summary['models'][m][task]=dict(rmse_uv=rmse,relative_l2_percent_uv=pair(task,m,region),wrong_frame_joint_rmse_ratio=float(np.linalg.norm(wrong)/np.linalg.norm(rmse)))
summary['decision']='Continuity improves spatial consistency and full-field v accuracy, but worsens hidden-sensor v and slightly worsens full-field u. Neither pooled variant beats the matched phase baseline. Treat this as a mixed accuracy result, not an overall denoising success.'
(out/'decision.json').write_text(json.dumps(summary,indent=2)+'\n')
z=np.load(out/'physics_minus_control_map.npz');xy=z['xy'];delta=z['rmse_delta']
fig,axs=plt.subplots(2,1,figsize=(11,7),layout='constrained')
for j,ax in enumerate(axs):
    lim=max(float(np.quantile(abs(delta[:,j]),.98)),1e-5)
    im=ax.scatter(*xy.T,c=delta[:,j],s=1,cmap='RdBu_r',vmin=-lim,vmax=lim,rasterized=True)
    ax.set(aspect='equal',xlabel='x/c',ylabel='y/c',title=f'{"uv"[j]} RMSE: continuity minus data-only; blue favors continuity')
    fig.colorbar(im,ax=ax,label='Velocity RMSE difference',extend='both')
fig.suptitle('Cycle four: identical 64 frames, 5 mask/noise draws; 98th-percentile color clipping')
fig.savefig(out/'gain_loss_map.png',dpi=170);plt.close(fig)
report=f'''# Matched pooled-model continuity ablation

## Decision

{summary['decision']} Divergence RMS falls by **{divgain:.2f}%**. This is an incompressibility-regularized model, not a verified full Navier–Stokes PINN. The result is a bounded one-seed, one-weight pilot on a previously inspected periodic same-case benchmark.

## Clean cycle-four scores

{chr(10).join(table)}

{chr(10).join(regional)}

The previous matched phase, interpolation and mean scores are reused from their preserved results, not refitted. Identical original case-file hashes, sensor IDs and evaluation points make these references directly comparable. Ridge remains a hidden-sensor-only reference (5.9252% u / 17.9865% v); raw hidden noisy readings are an extra-information noise reference (1.1387% / 5.0382%), not an available reconstruction input. Previous dense-supervised encoder and dense phase lookup are not matched sensor-only baselines and are not used here.

## Matching and supervision

Both models have 2,482 parameters and identical initialization, shared token MLP 4→32→16, mean pooling and tanh decoder 20→32→32→2. Train cycles 1–2 (128 frames), development cycle 3 (64), test cycle 4 (64); original 64 sensor IDs, reveal 48/hide 16, both velocity components removed for hidden sites. Both use the original saved 16/4/5 training/development/test mask/noise draws, seed 20261202, identical seed-487 batch sequence, AdamW lr .002 and weight decay .0001, batch 32, 3,000 updates. Checkpoint selection is minimum noisy development hidden-sensor MSE every 100 steps including step zero. Both selected step {cost['physics']['selected_step']}; no clean target or dense-field score selects weights/checkpoints.

Only noisy sensor targets supervise fitting. Clean training-sensor standard deviations originally calibrated sigma_u=0.0125951741 and sigma_v=0.0176291964; normalization is from the original noisy training bank. The added physics uses **coordinates only** from the fluid crop and training-frame phases, never dense velocity targets. Each case gets 32 independently sampled fluid collocation nodes per update (seed 8801). These are outside the swept ellipse. Complete matching, source hashes and checkpoint locks are in [protocol.json](results/protocol.json); unchanged original normalization/config/case banks live in the [previous experiment](../sensor_denoising_20261202/README.md). Primary controls reproduce its checkpoint parameters exactly (maximum difference 0) and its clean metrics numerically.

Data-only objective: mean((predicted u,v − noisy hidden u,v)²). Physics objective adds **0.01 mean((du/dx+dv/dy)²)**, fixed before final evaluation. Budget is matched by optimization updates, not wall-clock time. The scalar coefficient is tied to these stored chord/velocity conventions and is not claimed universal.

## Physics verification and exclusions

The documented flow is 2-D incompressible. Spatial continuity requires neither pressure nor viscosity, and zero divergence is preserved under the existing common velocity/chord units. Autograd differentiates physical de-normalized u,v with respect to **raw lab x,y**, through decoder coordinate scaling x/6,y/1.5. The frame latent, sensor observations and phase are held fixed in query-coordinate differentiation; trainable encoder/decoder parameters still receive gradients through the divergence objective. No temporal derivative is taken. The analytic divergence-free test yields zero; finite-difference versus decoder autograd differs by only 5.54e-5 or less. See [smoke.json](results/smoke.json).

Archive converter/plot metadata confirm ellipse axes (0.5,0.0625), laboratory coordinates/velocities, and y_b=.25 sin(4t), hence prescribed translation v_b=cos(4t). A training-only raw-frame diagnostic gives fluid finite-difference divergence RMS 0.003936 away from the body; this is a source-consistency check, not an exact discretized solver residual or training target. Near-wall stored samples are not exact boundary nodes and do not verify a no-slip condition. **Wall loss is disabled.** Viscosity/pressure conventions and the physical unsteady derivative of a same-frame sensor-conditioned decoder are not sufficiently verified, so momentum/vorticity losses are also disabled. Fixed-context query time differentiation alone would omit the evolving-latent contribution and is not asserted to be the physical time derivative.

[physics_verification.json](results/physics_verification.json) records archive source hashes and raw checks. A preliminary continuity-plus-assumed-wall trial was trained, then its evaluation was interrupted when boundary verification proved insufficient. It is preserved separately in [preliminary_wall_assumption/](preliminary_wall_assumption/) and excluded from this primary comparison and all conclusions; no test-score retuning followed. The primary continuity weight remained 0.01.

## Consistency, controls and costs

On the same 10,240 deterministic test collocation queries, divergence RMS is {physical['data_only']['divergence_rms']:.6f} data-only versus {physical['physics']['divergence_rms']:.6f} continuity. This is a point-sampled spatial consistency diagnostic, not a guarantee throughout the field. Hypothetical rigid-wall mismatches are saved but cannot establish boundary accuracy against unverified wall data.

Wrong-frame controls preserve visible IDs, target phase/query frame and exact additive noise, substituting readings from test slot (slot+16) mod 64. Their joint-RMSE ratios (wrong/correct) are {summary['models']['data_only']['hidden']['wrong_frame_joint_rmse_ratio']:.4f} hidden / {summary['models']['data_only']['field']['wrong_frame_joint_rmse_ratio']:.4f} field for data-only and {summary['models']['physics']['hidden']['wrong_frame_joint_rmse_ratio']:.4f} / {summary['models']['physics']['field']['wrong_frame_joint_rmse_ratio']:.4f} for continuity. Input sensitivity alone is not useful denoising. Permutation invariance and hidden-target mutation checks pass. Checkpoints are hash-locked before clean scoring and unchanged afterwards.

CPU, four Torch threads: training took {cost['data_only']['seconds']:.3f}s data-only and {cost['physics']['seconds']:.3f}s continuity. Checkpoint sizes are {(out/'data_only.pt').stat().st_size:,} / {(out/'physics.pt').stat().st_size:,} bytes. Median resident full-field inference (including one encoding, chunked decoding; excluding loading/scoring) is {timing['data_only']['full_field_median_ms']:.2f} / {timing['physics']['full_field_median_ms']:.2f} ms over 300,020 nonsensor fluid nodes, chunk 16,384. Training budget does not include smoke tests, source verification or final evaluation. No GPU/Slurm job was used.

## Aggregation and limitations

Relative L2 is 100 sqrt(sum(error²)/sum(truth²)), per component across identical points, frames and draws; RMSE is sqrt(mean(error²)) in stored velocity units. Equal node weights, not area weights. Field scoring uses all original 300,020 nonsensor fluid nodes, without changing coverage between models. Moving trailing-edge region: .25≤x<.8, |y−.25 sin(4t)|≤.3; near wake: .8≤x<2.5, |y|≤.6. Low reference v norms can enlarge percentages, so RMSE is reported alongside L2. [metrics.csv](results/metrics.csv) separates SD across five draws from SD across 64 frames; [draw_metrics.csv](results/draw_metrics.csv) and [frame_metrics.csv](results/frame_metrics.csv) retain those aggregations. This is one periodic trajectory with prior cycle-four inspection, not unseen-event or unseen-case generalization. Development loss was still falling at step 3,000; no convergence or universal claim about physics is warranted.

![Where continuity gains or loses against data-only](results/gain_loss_map.png)

## Runnable commands

From the project root, preserve existing outputs by choosing a new output directory:

```powershell
python specialist-checkout/experiments/pooled_physics_20261202/run.py --out specialist-checkout/experiments/pooled_physics_20261202/reproduction
python specialist-checkout/experiments/pooled_physics_20261202/verify_source.py
python specialist-checkout/experiments/pooled_physics_20261202/summarize.py
```

The last two commands inspect/build the original completed results. To evaluate the saved primary checkpoints without training:

```powershell
python specialist-checkout/experiments/pooled_physics_20261202/evaluate.py --checkpoints specialist-checkout/experiments/pooled_physics_20261202/results --out specialist-checkout/experiments/pooled_physics_20261202/evaluation_replay
```

Requires Python, NumPy, Torch and Matplotlib, plus preserved source prepared data, protocol and case banks. Output creation refuses an existing directory. Source scripts and existing results are preserved. Selected checkpoints: [data_only.pt](results/data_only.pt), [physics.pt](results/physics.pt). Exact active loss config: [config.json](results/config.json). Completion checks: [final_checks.json](results/final_checks.json).
'''
(HERE/'README.md').write_text(report,encoding='utf-8')
print(chr(10).join(table));print(json.dumps(summary,indent=2))
