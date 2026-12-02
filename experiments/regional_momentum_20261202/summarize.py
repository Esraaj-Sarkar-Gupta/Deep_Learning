"""Build the evidence-backed regional ablation handoff after final scoring."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
def read(p):return list(csv.DictReader(p.open()))
lock=json.loads((HERE/'selection_lock.json').read_text());selection=json.loads((HERE/'runs/selection.json').read_text());budget=lock['budget'];variant=lock['selected_variant']
dev=read(HERE/'selected_validation/regional_metrics.csv');test=read(HERE/'final_comparison/regional_metrics.csv');refs=read(HERE/'validation_reference_map/regional_metrics.csv')
def get(rows,name,region):return next(r for r in rows if r['method']==name and r['region']==region)
def uv(row,key='rmse'):return ' / '.join(f'{float(row[c+"_"+key]):.5f}' for c in 'uv')
def region_table(rows,methods):
    lines=['| Method | Upstream RMSE u / v | Near-body RMSE u / v | Wake RMSE u / v | Full RMSE u / v |','|---|---:|---:|---:|---:|']
    for name in methods:lines.append('| '+name+' | '+' | '.join(uv(get(rows,name,r)) for r in ['upstream','near_body','wake','full'])+' |')
    return '\n'.join(lines)
methods=['interpolation','uniform','wake_weighted']
if lock['upstream_blend_enabled']:methods.append('selected_upstream_blend')
devmethods=list(methods)
if lock['upstream_blend_trigger'] and not lock['upstream_blend_enabled']:devmethods.append('selected_upstream_blend')
ref_methods=['paper_M0_1200','paper_M2_1200','legacy_segmented_40k_reference','dense_encoder_reference']
ref_frames=read(HERE/'validation_reference_map/frame_metrics.csv');dev_frames=read(HERE/'selected_validation/frame_metrics.csv')
chosen={(r['view'],r['frame_slot'],r['region']):r for r in dev_frames if r['method']==variant}
consistent={}
for name in ref_methods:
    consistent[name]={}
    for region in ['upstream','near_body','wake']:
        data=[r for r in ref_frames if r['method']==name and r['region']==region]
        consistent[name][region]={c:float(np.mean([float(r[c+'_rmse'])<float(chosen[(r['view'],r['frame_slot'],r['region'])][c+'_rmse']) for r in data])) for c in 'uv'}
(HERE/'component_decision.json').write_text(json.dumps(dict(reference_win_fractions=consistent,choice='spatial low-rank decoder as a separate matched-supervision ablation; do not insert the existing rank-16 dense-trained weights',confound='legacy model fitted cycle-three sensors; encoder used dense history, dense cycle-three selection and current sensors; comparisons are descriptive'),indent=2))
rep=[]
for folder in sorted(HERE.glob('repeat_*')):
    if not (folder/'selection.json').exists():continue
    s=json.loads((folder/'selection.json').read_text());rep.append(s)
seed_lines=['| Seed | Wake-v relative improvement | Near-body-u relative change | Passes declared guard |','|---|---:|---:|---|']
for s in [selection,*rep]:seed_lines.append(f"| {s.get('seed',20261202)} | {100*s['wake_v_relative_improvement']:.3f}% | {100*s['near_body_u_relative_change']:.3f}% | {s['selected']=='wake_weighted'} |")
if variant!='wake_weighted':seed_note='The final weighted variant did not pass the predeclared guard, so the conditional additional-seed branch was not triggered. Only primary seed 20261202 was fitted; no cross-seed robustness is claimed.'
else:seed_note=f"The primary result triggered replication. {sum(s['selected']=='wake_weighted' for s in rep)}/{len(rep)} additional seeds passed the same guard. These are matched-pair checks, not a search for a lucky seed."
cost_lines=['| Budget | Variant | Updates per subnet / total | Fit+validation seconds |','|---|---|---:|---:|']
budget_lines=['| Budget | Uniform / weighted wake-v RMSE | Wake-v improvement | Uniform / weighted near-body-u RMSE | Near-body-u change |','|---|---:|---:|---:|---:|']
for b in [4800,12000]:
    base=HERE/f'runs/budget_{b}'
    if (base/'uniform/validation_final.json').exists() and (base/'wake_weighted/validation_final.json').exists():
        u=json.loads((base/'uniform/validation_final.json').read_text());w=json.loads((base/'wake_weighted/validation_final.json').read_text())
        vg=100*(1-w['wake']['rmse'][1]/u['wake']['rmse'][1]);uc=100*(w['near_body']['rmse'][0]/u['near_body']['rmse'][0]-1)
        budget_lines.append(f"| {b} | {u['wake']['rmse'][1]:.5f} / {w['wake']['rmse'][1]:.5f} | {vg:.3f}% | {u['near_body']['rmse'][0]:.5f} / {w['near_body']['rmse'][0]:.5f} | {uc:+.3f}% |")
    for name in ['uniform','wake_weighted']:
        path=HERE/f'runs/budget_{b}'/name/'cost.json'
        if path.exists():
            costs=json.loads(path.read_text());cost_lines.append(f"| {b} | {name} | {b//2} / {b} | {sum(x['seconds_including_validation'] for x in costs):.2f} |")
diag=json.loads((HERE/'selected_validation/constraint_diagnostics.json').read_text())['models'];coverage=json.loads((HERE/'final_comparison/coverage.json').read_text())
phys=['| Variant | Analytic wall RMSE u / v | Interface jump RMS u / v / p | Wake continuity / x-momentum / y-momentum RMS |','|---|---:|---:|---:|']
for name in ['uniform','wake_weighted']:
    d=diag[name];fmt=lambda a:' / '.join(f'{x:.5f}' for x in a)
    phys.append(f"| {name} | {fmt(d['analytic_wall_rmse_uv'])} | {fmt(d['interface_jump_rms_uvp'])} | {fmt(d['residual_rms_c_mx_my_by_region']['wake'])} |")
testrows=read(HERE/'final_comparison/frame_metrics.csv');adj=[r for r in testrows if r['region']=='full' and int(r['frame']) in [63,65]]
adjlines=['| Method | Frame | u RMSE | v RMSE |','|---|---:|---:|---:|']+[f"| {r['method']} | {r['frame']} | {float(r['u_rmse']):.5f} | {float(r['v_rmse']):.5f} |" for r in adj]
uf=get(dev,'uniform','wake');wf=get(dev,'wake_weighted','wake');iu=get(test,'interpolation','wake');su=get(test,variant,'wake')
test_gain=1-float(get(test,'wake_weighted','wake')['v_rmse'])/float(get(test,'uniform','wake')['v_rmse'])
near_change=float(get(test,'wake_weighted','near_body')['u_rmse'])/float(get(test,'uniform','near_body')['u_rmse'])-1
conclusion=f"At {budget:,} updates, the validation rule selected **{variant}**. On the reserved comparison, wake weighting changes wake-v RMSE by {-100*test_gain:+.2f}% and near-body-u RMSE by {100*near_change:+.2f}% against the matched uniform control. These test outcomes did not change the selection."
report=f'''# Regional momentum ablation results

{conclusion}

## Validation decisions

{region_table(dev,devmethods)}

The 4,800-budget monitoring trends triggered extension for both methods, as recorded in [extension_decision.json](runs/extension_decision.json). Final selection used the declared wake-v ≥1% improvement and near-body-u ≤2% degradation guard. The exact frozen decision and checkpoint hashes are in [selection_lock.json](selection_lock.json). No 124-frame target values entered training, extension or variant/blend selection.

{chr(10).join(budget_lines)}

Budget sensitivity matters: a small-budget win need not retain the same near-body tradeoff after longer fitting. Both new models also benefit from more updates than the original 1,200-update pilot; only the equal-budget uniform/weighted contrast estimates the regional-loss change.

Validation has 63 distinct cycle-three timestamps and two correlated, phase-folded segment views at 8,192 common nonsensor points. Frame 128 was excluded because it is observed in the paper task. This is same-case periodic reconstruction, not independent-trajectory generalization or future-time extrapolation. The 124-frame final set was seen in the earlier pilot, so “reserved” applies to this new ablation's selection loop, not an untouched project-wide test.

## Reserved 124-timestamp comparison

{region_table(test,methods)}

Full regional componentwise relative L2 percentages are retained alongside RMSE in [final regional metrics](final_comparison/regional_metrics.csv). All models and interpolation use the same {coverage['nodes']:,} common fluid nodes per timestamp. Each component's RMSE is sqrt(total squared error / node-frame count); relative L2 is 100 sqrt(total squared error / total reference energy). Node weighting is equal, not area weighting. Region masks are fixed from geometry/motion and partition the common field with an additional “other” region. No clean reference pressure exists.

The selected PINN's wake-v error is {'below' if float(su['v_rmse'])<float(iu['v_rmse']) else 'above'} interpolation on this reserved comparison. Judge every regional/component result rather than treating full-field aggregation as a universal winner.

## Repeated seeds

{chr(10).join(seed_lines)}

{seed_note} All candidates use the same observations and collocation sequence within each seed's pair, and the same validation sample. Seed changes alter initialization and training sampling together. Reported variation is seed sensitivity on one periodic case, not an uncertainty interval for unseen trajectories.

## Upstream blend

The predeclared upstream interpolation-win fractions were {lock['upstream_interpolation_win_fraction']['u']:.3f} for u and {lock['upstream_interpolation_win_fraction']['v']:.3f} for v across frame/view pairs. Trigger: **{lock['upstream_blend_trigger']}**; retained after direct validation checks: **{lock['upstream_blend_enabled']}**. The gate uses coordinates only: interpolation coefficient one at x≤−1.2, zero at x≥−.8, with a quintic transition and no fitted amplitude/width.

Candidate support covers **{100*coverage['blend_support_fraction']:.3f}%** of common field nodes; **{100*coverage['fully_interpolation_fraction']:.3f}%** are in its fully interpolated strip. Actual enabled support is **{100*coverage['active_blend_support_fraction']:.3f}%**. The rest retains the selected PINN; near-body and wake predictions are numerically identical to that PINN. This blend is an accuracy hybrid, not a newly trained PDE-constrained model.

## Where the other models win and what to borrow

{region_table(refs,ref_methods)}

All reference rows use the same cycle-three points, actual fields, region masks and phase-equivalent views. However, the legacy 40k segmented PINN fitted cycle-three sensor readings, and the replacement encoder was trained on dense historical fields, selected using dense cycle three, and sees 64 clean current sensors. Their rows are **descriptive and unequal-information references**, not fair competitors for this five-bulk-snapshot temporal task. The original paper M0/M2 rows are frozen 1,200-update references, not matched-budget models.

[component_decision.json](component_decision.json) records per-component, per-region frame/view win fractions against the selected current PINN. The strongest component hypothesis is the replacement encoder's **spatial low-rank decoder**, separately retrained under an explicitly matched data budget. We do not graft its existing rank-16 weights into this comparison, because those weights encode many additional dense snapshots. Directly comparing errors does not isolate whether the architecture or the extra information caused its advantage.

![Original pilot validation winner map](validation_reference_map/winner_map.png)

## Surface and interface checks

{chr(10).join(phys)}

Analytic-wall errors supplement near-body CFD errors because the prepared dense crop excludes the closest swept-solid strip. Residuals use identical random fluid queries (seed 9307); these are constraint diagnostics without dense training targets. Pressure jumps use independently gauged inferred pressure, not pressure-reference error. Exact interface ownership is the later segment. Adjacent withheld frames are separate:

{chr(10).join(adjlines)}

## Budget and reproducibility

{chr(10).join(cost_lines)}

The two methods have identical mean-one total momentum weight, data/wall objectives, architecture, first initialization and optimizer schedule. Every batch hash matched. Later subnetworks inherit their own preceding final weights; those inherited values may differ as a consequence of the objective. The 12k pair was scheduled concurrently with four CPU threads per model, so per-model times overlap; compare model updates separately from joint elapsed time. Extra failed/interrupted development work is retained separately and is excluded from the final model lineages, not hidden as equal training compute. This includes the corrected validation-endpoint smoke and an aborted serial 12k warmup.

Environment/configuration, model-selection logic, commands and site-specific Slurm files are documented in [README.md](README.md). Checkpoints are under [runs/](runs/), validation outputs under [selected_validation/](selected_validation/), and final outputs under [final_comparison/](final_comparison/). No original experiment/checkpoint was overwritten.
'''
(HERE/'RESULTS.md').write_text(report,encoding='utf-8')
print(conclusion);print(region_table(test,methods))

# Validation-only gain/loss maps, with a common matched sample across methods.
z=np.load(HERE/'selected_validation/predictions.npz');xy=z['xy'];truth=z['truth']
delta=np.sqrt(((z['wake_weighted']-truth[None])**2).mean((0,1)))-np.sqrt(((z['uniform']-truth[None])**2).mean((0,1)))
fig,axs=plt.subplots(2,1,figsize=(11,6),layout='constrained')
for j,ax in enumerate(axs):
    limit=max(float(np.quantile(abs(delta[:,j]),.98)),1e-5)
    im=ax.scatter(*xy.T,c=delta[:,j],s=3,cmap='RdBu_r',vmin=-limit,vmax=limit)
    ax.axvline(-.8,color='black',lw=.7);ax.axvline(.8,color='black',lw=.7)
    ax.set(aspect='equal',xlabel='x/c',ylabel='y/c',title=f'{"uv"[j]}: weighted minus uniform validation RMSE; blue favors weighting')
    fig.colorbar(im,ax=ax,label='Velocity RMSE difference',extend='both')
fig.savefig(HERE/'selected_validation/gain_loss_map.png',dpi=170);plt.close(fig)
with (HERE/'RESULTS.md').open('a',encoding='utf-8') as f:f.write('\n![Wake weighting gains and losses](selected_validation/gain_loss_map.png)\n')

fig,axs=plt.subplots(1,2,figsize=(12,4),layout='constrained')
for b in [4800,12000]:
    for name,color in [('uniform','tab:blue'),('wake_weighted','tab:orange')]:
        path=HERE/f'runs/budget_{b}'/name/'validation_history.json'
        if not path.exists():continue
        history=json.loads(path.read_text());x=[r['total_update'] for r in history]
        for ax,key in zip(axs,['wake_v_rmse','near_body_u_rmse']):
            ax.plot(x,[r[key] for r in history],color=color,linestyle='--' if b==4800 else '-',marker='.',label=f'{name}, {b} budget')
for ax,region,component in [(axs[0],'wake','v'),(axs[1],'near_body','u')]:
    ax.axhline(float(get(dev,'interpolation',region)[component+'_rmse']),color='gray',lw=1,label='interpolation')
    ax.set(xlabel='Total optimizer updates',ylabel='Validation RMSE',title=f'{region}: {component}');ax.legend(fontsize=7)
fig.suptitle('Fresh runs at each budget; fixed phase-folded cycle-three validation')
fig.savefig(HERE/'selected_validation/validation_curves.png',dpi=170);plt.close(fig)
with (HERE/'RESULTS.md').open('a',encoding='utf-8') as f:f.write('\n![Validation curves across both budgets](selected_validation/validation_curves.png)\n')
