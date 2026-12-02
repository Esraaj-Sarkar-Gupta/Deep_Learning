"""Summarize the completed frozen pilot without changing model choices."""
import csv,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'pilot'
rows=list(csv.DictReader((OUT/'metrics.csv').open()))
cost=json.loads((OUT/'training_cost.json').read_text());phys=json.loads((OUT/'physics_and_interface.json').read_text())
manifest=json.loads((OUT/'manifest.json').read_text());protocol=json.loads((OUT/'evaluation_protocol.json').read_text())
def value(m,c,key='relative_l2_percent',region='full'):
    return float(next(r[key] for r in rows if r['method']==m and r['component']==c and r['region']==region))
def pair(m,key,region='full'):return ' / '.join(f'{value(m,c,key,region):.4f}' for c in 'uv')
lines=['| Method | RMSE u / v | Relative L2 % u / v | Mean snapshot rRMSE % u / v |','|---|---:|---:|---:|']
for m in ['interpolation','M0','M2']:
    lines.append(f"| {m} | {pair(m,'rmse')} | {pair(m,'relative_l2_percent')} | {pair(m,'mean_snapshot_rRMSE_percent')} |")
yesno=lambda b:'Yes' if b else 'No'
decision=dict(m0_beats_interpolation_v=value('M0','v')<value('interpolation','v'),m2_beats_interpolation_v=value('M2','v')<value('interpolation','v'),
    m2_beats_m0_v=value('M2','v')<value('M0','v'),primary='vertical velocity on all withheld intermediate timestamps and common fluid scoring nodes',
    matched_total_updates=1200,converged=False,pressure_reference_available=False)
(OUT/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
regional=['| Region | Method | RMSE u / v | Relative L2 % u / v |','|---|---|---:|---:|']
for region in ['near_body','wake']:
    for m in ['interpolation','M0','M2']:regional.append(f"| {region} | {m} | {pair(m,'rmse',region)} | {pair(m,'relative_l2_percent',region)} |")
physical=['| Method | Divergence RMS | x/y momentum residual RMS | Analytic wall RMSE u / v |','|---|---:|---:|---:|']
for m in ['M0','M2']:
    p=phys[m];r=p['residual_rms_c_mx_my'];physical.append(f"| {m} | {r[0]:.5f} | {r[1]:.5f} / {r[2]:.5f} | {' / '.join(f'{x:.5f}' for x in p['wall_rmse_uv'])} |")
timing=['| Method / network | Updates | Fit seconds | Parameters | Checkpoint bytes |','|---|---:|---:|---:|---:|']
for m in ['M0','M2']:
    for c in cost[m]:
        j=c['segment'];timing.append(f"| {m} / {j} | {c['steps']} | {c['seconds']:.3f} | {c['parameters']} | {(OUT/f'{m}_segment{j}.pt').stat().st_size} |")
last=[]
for m in ['M0','M2']:
    logs=list(csv.DictReader((OUT/(m+'_losses.csv')).open()))
    for seg in sorted({r['segment'] for r in logs}):
        a=[r for r in logs if r['segment']==seg]
        last.append(f"- {m} segment {seg}: logged total loss {float(a[0]['total']):.5f} → {float(a[-1]['total']):.5f}; last three logged values {', '.join(f'{float(r["total"]):.5f}' for r in a[-3:])}.")
adj=['| Model | Adjacent withheld frame | u L2 % | v L2 % | v RMSE |','|---|---:|---:|---:|---:|']
for r in phys['adjacent_withheld_frames']:
    adj.append(f"| {r['method']} | {r['frame']} | {float(r['u_l2_pct']):.4f} | {float(r['v_l2_pct']):.4f} | {float(r['v_rmse']):.4f} |")
cpu_m0=sum(c['seconds'] for c in cost['M0']);cpu_m2=sum(c['seconds'] for c in cost['M2'])
report=f'''# First moving-boundary PINN comparison

## Three answers

1. **Did it beat temporal interpolation?** On the preregistered primary vertical-velocity aggregate: M0 **{yesno(decision['m0_beats_interpolation_v'])}**, M2 TD+TL **{yesno(decision['m2_beats_interpolation_v'])}**. Compare component and regional results below; this verdict does not imply pressure accuracy.
2. **Did sequential TD+TL improve on M0 at matched total updates?** **{yesno(decision['m2_beats_m0_v'])}** for primary v error. Each method received 1,200 updates with identical batch counts and observed arrays. Measured times differ ({cpu_m0:.2f}s M0; {cpu_m2:.2f}s M2 total), so this is matched update count, not exactly matched elapsed seconds. A TD-without-TL ablation was not run: any difference belongs to the decomposition-plus-transfer package and cannot isolate transfer alone.
3. **Which deviations matter most?** Our Re=300,h=.25,k=4 case differs from the published periodic Re=500 case; the pilot is dramatically shorter; local time scaling, tanh/Xavier, minibatches and loss weights include documented defaults; observations are only approximately phase-aligned; vorticity-biased sampling is omitted; scoring excludes the swept-solid strip. Original solver input and reference pressure are unavailable. These prevent a claim of reproducing published scores.

## Main common-fluid comparison

{chr(10).join(lines)}

Both components are scored at {protocol['common_hull_nodes']:,} common swept-safe fluid nodes per frame ({100*protocol['coverage']:.3f}% of {protocol['prepared_fluid_nodes']:,} prepared nodes), over {protocol['withheld_frames']} withheld frames. All primary timestamps lie strictly between observed snapshots. The observation grid contains {manifest['spatial_samples']:,} bulk nodes and {manifest['inlet_samples']} inlet nodes per observed snapshot. Global relative L2 and arithmetic mean of frame-wise relative RMS ratios are both reported; they are not assumed interchangeable. RMSE is in stored velocity units. Dense velocity fields at withheld times are never fitted or used for checkpoint selection. This is temporal reconstruction from bulk observations, not the earlier sparse live-sensor benchmark.

{chr(10).join(regional)}

Full machine-readable outputs: [metrics.csv](pilot/metrics.csv), [frame_metrics.csv](pilot/frame_metrics.csv), [manifest.json](pilot/manifest.json), [evaluation_protocol.json](pilot/evaluation_protocol.json).

## Physics and interface diagnostics

{chr(10).join(physical)}

Diagnostics use identical deterministic spatial/time queries for both models and the analytic moving-wall velocity; these are constraint violations, not pressure-reference error. No pressure error can be reported: the fifth archive scalar remains unidentified. Gauge is the documented soft point constraint p(6,1.5,t)=0. Independent segment gauges are not aligned to unknown CFD pressure.

At t={phys['interface']['time']:.4f}, the RMS jump between M2's two networks is u/v/p = {' / '.join(f'{v:.5f}' for v in phys['interface']['uvp_jump_rms'])}. The router uses the later network at that shared endpoint. No smoothing hides this discrepancy, and no interface penalty was added. Adjacent withheld times are reported separately:

{chr(10).join(adj)}

## Training, memory and inference

{chr(10).join(timing)}

M2 retains two 91,603-parameter models (183,206 stored trainable parameters) and evaluates the routed one. The maximum whole-process resident peak recorded during fitting was {max(c['process_peak_resident_bytes'] for v in cost.values() for c in v)/2**20:.1f} MiB, including runtime/data preparation; this is not a network-only allocation. Timing varies with CPU load and cache state. Resident chunked inference timings are in [inference.json](pilot/inference.json).

{chr(10).join(last)}

Logged losses are stochastic minibatch observations, not a held-out convergence certificate. At this short budget both methods remain undertrained; declining endpoint losses warrant a longer preregistered budget rather than a claim of converged superiority. Final weights were retained without inspecting withheld errors. Actual sequential transfer deltas were zero; every checkpoint's hash was locked before scoring and unchanged afterwards. See [training_cost.json](pilot/training_cost.json), [smoke.json](pilot/smoke.json), [final_checks.json](pilot/final_checks.json).

Using measured CPU throughput only, a rough linear extrapolation is {cpu_m0/1200*1500000/3600:.1f} CPU-hours for the 1.5M-update M0 and {cpu_m2/1200*1500000/3600:.1f} CPU-hours for the equal-total M2. These are projections, not measured full runs; GPU throughput must be benchmarked on the target Slurm node. The original per-network preset doubles the sequential total to 3M. No production run was launched.

![CFD and model velocities with shared-scale errors](pilot/comparison.png)

![Loss histories at matched total updates](pilot/loss_curves.png)

All equations, assumptions, commands, segment convention, full presets and Slurm instructions are in [README.md](README.md). Run `python specialist-checkout/experiments/mbpinn_paper_20261202/summarize.py` from the project root to rebuild this results report after evaluation.
'''
(HERE/'RESULTS.md').write_text(report,encoding='utf-8')
print(chr(10).join(lines));print(json.dumps(decision,indent=2))
