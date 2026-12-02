"""Enforce conditional repeats; lock validation decision before reserved scoring."""
import json
import numpy as np
from run import HERE
from train import js,sha

def main():
    first=HERE/'seed_20261202';selection=json.loads((first/'selection.json').read_text())
    seeds=[20261202]+([20261203,20261204] if selection['passed'] else [])
    scores={};decisions={}
    for seed in seeds:
        root=HERE/f'seed_{seed}'
        match=json.loads((root/'matching.json').read_text());assert match['batch_hashes_identical'] and match['first_base_initialization_identical']
        decisions[str(seed)]=json.loads((root/'selection.json').read_text())
        scores[seed]={name:json.loads((root/'budget_12000'/name/'validation_final.json').read_text()) for name in ['uniform','gated']}
    mean={name:{region:np.mean([scores[s][name][region]['rmse'] for s in seeds],axis=0) for region in ['wake','near_body','transition']} for name in ['uniform','gated']}
    gain=1-mean['gated']['wake'][1]/mean['uniform']['wake'][1]
    changes={f'{r}_{c}':mean['gated'][r][i]/mean['uniform'][r][i]-1 for r in ['near_body','transition'] for i,c in enumerate('uv')}
    passed=bool(selection['passed'] and gain>=.01 and all(v<=.02 for v in changes.values()))
    result=dict(selected='gated' if passed else 'uniform',seeds=seeds,individual_decisions=decisions,
        mean_wake_v_improvement=float(gain),mean_guard_changes={k:float(v) for k,v in changes.items()},
        conditional_repeats='completed' if selection['passed'] else 'not run because primary validation guard failed',
        primary_seed=20261202,primary_checkpoint_sha256=selection['checkpoint_sha256'],
        final_comparison_rule='primary-seed uniform and retained gated (if any), plus interpolation; no seed chosen using final errors',
        validation='63 cycle-three timestamps x 8192 fixed points x two correlated folded views',
        final_holdout='124 previously inspected same-case timestamps; reserved within this comparison')
    path=HERE/'selection_lock.json';assert not path.exists();js(path,result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
