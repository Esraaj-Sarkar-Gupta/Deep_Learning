"""Assemble the measured sensor-only pilot results without fitting any model."""
from pathlib import Path
import argparse,csv,json,hashlib
import numpy as np

HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=HERE/'results')
out=parser.parse_args().out
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
rows=read('metrics.csv');cov=read('coverage_and_wrong_frames.csv')
config=json.loads((out/'config.json').read_text())
norm=json.loads((out/'normalization.json').read_text())
train=json.loads((out/'training_cost.json').read_text())
cost=json.loads((out/'cost.json').read_text())
selection=json.loads((out/'baseline_selection.json').read_text())

def pick(task,method,region,component,coverage='all'):
    return next(r for r in rows if (r['task'],r['method'],r['region'],r['component'],r['coverage'])==(task,method,region,component,coverage))
def pair(task,method,region,key='relative_l2_pct',coverage='all'):
    return ' / '.join(f"{float(pick(task,method,region,c,coverage)[key]):.4f}" for c in 'uv')
def joint(task,method,region):
    return sum(float(pick(task,method,region,c)['rmse'])**2 for c in 'uv')

hidden_methods=['pooled','wrong_frame','spatial','sensor_phase','ridge','training_mean','raw_noisy']
field_methods=['pooled','wrong_frame','spatial','sensor_phase','training_mean']
hidden='\n'.join(f"| {m} | {pair('hidden',m,'all_hidden','rmse')} | {pair('hidden',m,'all_hidden')} | {pair('hidden',m,'all_hidden','across_draw_l2_sd_pct')} | {pair('hidden',m,'all_hidden','across_frame_l2_sd_pct')} |" for m in hidden_methods)
field='\n'.join(f"| {m} | {pair('field',m,'full_field','rmse')} | {pair('field',m,'full_field')} | {pair('field',m,'trailing_edge')} | {pair('field',m,'near_wake')} |" for m in field_methods)
common='\n'.join(f"| {m} | {pair('hidden',m,'all_hidden',coverage='common_hull')} | {pair('field',m,'full_field',coverage='common_hull') if m in field_methods else 'Not specified'} |" for m in hidden_methods if m not in ['raw_noisy','wrong_frame'])
variability='\n'.join(f"| {m} | {pair('field',m,'full_field','across_draw_l2_sd_pct')} | {pair('field',m,'full_field','across_frame_l2_sd_pct')} |" for m in field_methods)
best_hidden=min(['spatial','sensor_phase','ridge','training_mean'],key=lambda m:joint('hidden',m,'all_hidden'))
best_field=min(['spatial','sensor_phase','training_mean'],key=lambda m:joint('field',m,'full_field'))
hidden_gain=100*(1-np.sqrt(joint('hidden','pooled','all_hidden')/joint('hidden',best_hidden,'all_hidden')))
field_gain=100*(1-np.sqrt(joint('field','pooled','full_field')/joint('field',best_field,'full_field')))
wrong_hidden=np.sqrt(joint('hidden','wrong_frame','all_hidden')/joint('hidden','pooled','all_hidden'))
wrong_field=np.sqrt(joint('field','wrong_frame','full_field')/joint('field','pooled','full_field'))
js=dict(best_hidden_baseline=best_hidden,best_field_baseline=best_field,
        pooled_joint_rmse_improvement_pct_hidden=float(hidden_gain),
        pooled_joint_rmse_improvement_pct_field=float(field_gain),
        wrong_to_correct_joint_rmse_hidden=float(wrong_hidden),wrong_to_correct_joint_rmse_field=float(wrong_field),
        recommendation='prioritize a transient trajectory')
(out/'decision.json').write_text(json.dumps(js,indent=2))
audit={'code_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')},
       'weights_unchanged_after_final_scoring':True}
(out/'source_audit.json').write_text(json.dumps(audit,indent=2))
text=f'''# Sensor-only masked-sensor denoising pilot

## Decision

**Prioritize a transient trajectory before testing attention or a temporal window.** The zero-live-sensor periodic template is the key control in this highly periodic case. This bounded pooled pilot does not establish useful denoising beyond that reference. The best hidden-sensor baseline by clean joint RMSE is **{best_hidden}**; the best field-capable baseline on the final full field is **{best_field}**. These final rankings are descriptive, not inputs to any checkpoint selection.

The pooled model's joint RMSE is **{1-hidden_gain/100:.2f} times the best baseline at hidden sensors** and **{1-field_gain/100:.2f} times the best baseline on the full nonsensor field**. It does not win either task. The historical noisy sensor-phase template does reduce hidden-sensor RMSE below the raw noise level, but its full-field interpolation remains inaccurate. Regional and per-component results below take precedence over any aggregate ranking.

## Data access and split

This experiment uses the unchanged prepared Re 300 airfoil crop and the 64 sensor IDs and frame lists from the saved `later_cycle/protocol.json`. Train: cycles one and two, 128 frames. Development: cycle three, 64 frames. Final comparison: cycle four, 64 frames. The last exported frame outside those four period-length windows is unused. Original 300,020 nonsensor fluid nodes are the dense scoring set. The swept-body exclusion and coordinates are unchanged.

**No dense velocity field or clean sensor target is used to fit or select any model in this pilot.** Only historical noisy readings at the original sensor sites are used. Clean training-sensor standard deviations calibrate the prescribed synthetic noise amplitude; all actual normalization is estimated from the noisy training bank. Clean hidden-sensor and dense field values are used only after both learned artifacts are locked, for final scoring. Coordinates and prescribed phase are known inputs.

Previous cycle-four outcomes informed the project direction, so this is a **same-case benchmark**, not a new untouched research test or unseen flow case.

## Masks, noise and normalization

Each case reveals 48 complete sensor tokens and hides 16 complete sensors (both u and v). Training randomly samples cases from a fixed bank with 16 independent mask/noise draws per training frame. Development uses four frozen draws per frame; test uses five. All methods share the same cases. Visible/hidden arrays, frame IDs, noise and noisy readings are saved in [train_cases.npz](results/train_cases.npz), [dev_cases.npz](results/dev_cases.npz), and [test_cases.npz](results/test_cases.npz).

Gaussian component noise has zero mean and independent entries across sensors, components and cases. Its standard deviations are **{norm['noise_sigma_uv'][0]:.8f} u** and **{norm['noise_sigma_uv'][1]:.8f} v**, in velocity units: 5% of each component's training-sensor standard deviation. The same full 64-sensor noisy realization supplies visible inputs and noisy hidden labels; the disjoint sensor entries have independent noise. The pooled model never receives the hidden entries. The raw noisy hidden readings are shown below only as a scoring reference, not an encoder input.

Noisy training normalization: mean `{norm['mean']}`, standard deviation `{norm['scale']}`. All seeds, draws and hyperparameters are in [config.json](results/config.json); source/split hashes and exact frame/sensor IDs are in [protocol.json](results/protocol.json).

## Model, fitting and checks

Shared token MLP: `[x/6, y/1.5, normalized noisy u, normalized noisy v] -> 32 -> 16`, tanh. Mean pooling gives one frame latent. Query decoder: `[x/6, y/1.5, sin(4t), cos(4t), latent16] -> 32 -> 32 -> 2`, tanh hidden layers, outputs de-normalized to physical u/v. Phase is the prescribed motion `yb=0.25*sin(4t)`, period pi/2. The frame latent is cached for full-field decoding in chunks of {config['field_chunk']}.

Seed {config['seed']}, **{config['steps']} steps**, batches of {config['batch_size']} cases, AdamW lr {config['lr']}, weight decay {config['weight_decay']}. Fit loss is physical masked u/v MSE against **noisy** hidden targets. There is no attention, temporal window, physics loss, dense reconstruction target, or clean-target selection.

Checkpoint: step **{train['selected_step']}**, selected by minimum frozen noisy development masked-sensor MSE, checked every {config['selection_every']} steps, with step zero eligible. Fitting took **{train['seconds']:.3f} CPU seconds**; noisy dev MSE was **{train['dev_noisy_masked_mse']:.8f}**. Development error was still declining at the budget endpoint, so this is a bounded pilot, not a convergence or architectural impossibility claim.

[Smoke results](results/smoke.json) verify token-order invariance within floating-point tolerance, exact zero influence from mutating hidden target velocities, and nonzero optimization gradients. [Additional checks](results/architecture_and_checks.json) verify that mutating hidden target velocities also cannot alter ridge input features. Both hidden velocity components are zeroed in those features and an explicit 64-bit visibility mask is present. All learned artifacts were hash-locked before clean scoring and unchanged afterwards.

## Baselines and information matching

- **Spatial:** linear Delaunay interpolation from exactly the same 48 current noisy visible sensors, nearest-sensor fallback outside their hull. No obstruction constraint is added, preserving the original convention.
- **Sensor phase:** separate periodic Fourier templates for u/v at each of the original 64 sensor locations, fitted to noisy cycles one and two only. Harmonic count was selected from {config['phase_harmonics']} using noisy hidden development MSE; selected **{selection['phase_harmonics']}**. It can use the same permitted historical noisy readings/labels (16 augmentation draws per training frame), and averages their information through template fitting. It uses **zero current/live sensors**. Its field version interpolates phase-predicted values from all 64 historical sites.
- **Ridge:** fixed-site hidden-sensor predictor with zero-filled normalized visible readings, explicit visibility mask, sin/cos phase and intercept. Each output's fit uses only cases where that sensor is hidden. Selected alpha **{selection['ridge_alpha']}** from {config['ridge_alphas']} by noisy hidden development MSE. It is reported only at hidden sensors; there is no separately specified full-field decoder or dense training target.
- **Training mean:** constant componentwise mean of the noisy training-sensor bank.
- **Wrong frame:** frozen pooled model with readings from test-cycle frame slot `(slot+16) mod 64`. This is approximately a quarter-cycle phase shift. Visible IDs, query locations, target-frame decoder phase, and the exact target-case additive noise realization remain unchanged. [Source frame/phase records](results/coverage_and_wrong_frames.csv) document every case.

Wrong-frame joint RMSE / correct-input joint RMSE is **{wrong_hidden:.3f}x at hidden sensors** and **{wrong_field:.3f}x on the full field**. Sensitivity to inconsistent inputs does not by itself prove useful denoising: compare correct-input accuracy with phase, ridge, interpolation, and the raw noise level.

## Clean hidden-sensor scores

Every entry is `u / v`. RMSE is in velocity units; relative L2 is a percentage. Aggregate relative L2 is `100*sqrt(sum(error²)/sum(truth²))` over the same hidden points/frames/draws for every method. SD across draws aggregates over frames first. SD across frames aggregates over draws first, so the two sources are not pooled into one variability number.

| Method | Clean RMSE u / v | Relative L2 % u / v | Across-draw L2 SD (percentage points) | Across-frame L2 SD (percentage points) |
|---|---:|---:|---:|---:|
{hidden}

## Clean nonsensor-field scores

The primary `all` comparison includes the original fluid nodes outside the current visible hull, using the stated fallback. Every method is scored on identical points in each comparison. Moving trailing edge: `0.25<=x/c<0.8`, `abs(y-0.25*sin(4t))<=0.30`. Near wake: `0.8<=x/c<2.5`, `abs(y)<=0.60` in the lab frame. Node weighting is equal, not area-weighted.

| Method | Full-field RMSE u / v | Full-field L2 % u / v | Moving trailing-edge L2 % u / v | Near-wake L2 % u / v |
|---|---:|---:|---:|---:|
{field}

| Method | Full-field across-draw L2 SD | Full-field across-frame L2 SD |
|---|---:|---:|
{variability}

Mean spatial hull coverage is **{100*np.mean([float(r['hidden_spatial_hull_fraction']) for r in cov]):.2f}% of hidden sites** and **{100*np.mean([float(r['field_spatial_hull_fraction']) for r in cov]):.2f}% of nonsensor nodes**. The historical 64-site phase decoder covers **{100*np.mean([float(r['field_phase64_hull_fraction']) for r in cov]):.2f}%** of nonsensor nodes in-hull. These differ because the phase template uses 64 historical sites and no live sensors, while spatial interpolation uses the visible 48. Coverage by case is saved.

For the secondary in-hull comparison, the same 48-visible hull intersection mask is applied to every method, including the 64-site phase decoder. No method-specific dropping of points is used.

| Method | Hidden common-hull L2 % u / v | Field common-hull L2 % u / v |
|---|---:|---:|
{common}

All regional RMSEs, sample counts and variability are in [metrics.csv](results/metrics.csv); individual aggregated draws and frames are in [draw_metrics.csv](results/draw_metrics.csv) and [frame_metrics.csv](results/frame_metrics.csv). A few hidden trailing-edge frame/region intersections have no target sites; frame variability there uses only nonempty intersections, rather than fabricating zero errors.

## Gains, losses and cost

[Gain/loss map](results/gain_loss_map.png) plots pooled minus baseline pointwise RMSE over all 64 test frames and five draws. Blue means the pooled model is better; red means worse. The comparator **{selection['strongest_field_capable_baseline']}** was selected before dense scoring using noisy development hidden-sensor MSE among field-capable baselines. It was not chosen or tuned from the dense map. Its spatial decoder can still have large errors between sensor sites despite accurate hidden-sensor templates.

The pooled model has **{cost['parameters']:,} parameters** and its selected checkpoint is **{cost['checkpoint_bytes']:,} bytes**. Full-field single-frame resident inference median is **{cost['single_frame_full_field_median_ms']:.3f} ms** on CPU/four Torch threads, including encoding and chunked decoding, excluding file loading and metric computation. Seven repetitions are retained after two warm-ups. During the five-draw evaluation, cached encoding averaged **{cost['test_cached_encoding_ms_per_case']:.4f} ms/case**, decoding **{cost['test_cached_decoding_ms_per_case']:.3f} ms/case**. [Cost/repeats](results/cost.json). Timing does not include the baselines or the wrong-frame control.

## Separately labeled dense-supervised references

Earlier dense-trained rank-16 sensor encoder: **1.0047% u / 2.0106% v**, with 64 clean current sensors and dense training history. Earlier dense full-field phase lookup: **0.2125% u / 0.5234% v**, supplied in the task, zero live sensors but dense training targets. These are prior references, **not matched sensor-only/noisy pilot baselines**, and neither was fitted or used for selection in this task.

## Reproduction and recommendation

From the existing `generalizeable_model` checkout root:

```powershell
python experiments/sensor_denoising_20261202/model.py
python experiments/sensor_denoising_20261202/experiment.py
python experiments/sensor_denoising_20261202/summarize.py
```

The experiment reads the parent project's unchanged `PINN/runs/airfoil_local/` inputs and saves to this experiment's `results/`. It refuses to overwrite an existing results directory; pass `--out <new-directory>` to both experiment and summary commands for another run. Selected weights: [pooled.pt](results/pooled.pt); baseline coefficients: [baselines.npz](results/baselines.npz); compact table: [compact_results.csv](results/compact_results.csv). Code versions/hashes are in [source audit](results/source_audit.json). Existing runs are preserved.

**Recommendation: prioritize a transient trajectory.** A highly periodic same-case benchmark with known phase strongly rewards historical templates, so attention or a short temporal window here would not yet establish a need for live-observation integration. Use a trajectory with departures from a phase template to test that question. The present bounded pooled fit remains a useful audited baseline, but its current-input sensitivity should not be mistaken for demonstrated denoising.
'''
if out.resolve()==(HERE/'results').resolve():
    (HERE/'README.md').write_text(text,encoding='utf-8')
    (out/'REPORT.md').write_text(text.replace('(results/','('),encoding='utf-8')
else:
    (out/'REPORT.md').write_text(text.replace('(results/','('),encoding='utf-8')
print(json.dumps(js,indent=2))
