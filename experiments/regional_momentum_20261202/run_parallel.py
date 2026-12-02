"""Run independent matched variants concurrently, four CPU threads each."""
import argparse,json,multiprocessing,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from train import fit_pair,js,sha

def worker(label,total,root,payload,cfg):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    obs=dict(np.load(payload/'observations.npz'));val=dict(np.load(payload/'validation.npz'));manifest=json.loads((payload/'paper_manifest.json').read_text())
    fit_pair(total,root,obs,manifest,val,torch.device('cpu'),cfg,only_variant=label)

def main():
    p=argparse.ArgumentParser();p.add_argument('--payload',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--budget',type=int,required=True);p.add_argument('--seed',type=int,default=20261202);p.add_argument('--continue-existing',action='store_true');a=p.parse_args()
    if not a.continue_existing:a.out.mkdir(parents=True,exist_ok=False)
    else:assert a.out.is_dir()
    cfg=dict(seed=a.seed,device='cpu',threads_per_model=4,concurrent_models=2,budget=a.budget,momentum_strength=3.,
             normalization='per batch mean one',observations_sha256=sha(a.payload/'observations.npz'),validation_sha256=sha(a.payload/'validation.npz'))
    js(a.out/f'parallel_config_{a.budget}.json',cfg)
    budget=a.out/f'budget_{a.budget}';budget.mkdir(exist_ok=False)
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs=[pool.submit(worker,name,a.budget,a.out,a.payload,cfg) for name in ['uniform','wake_weighted']]
        for future in jobs:future.result()
    hashes={name:json.loads((budget/name/'batch_hashes.json').read_text()) for name in ['uniform','wake_weighted']}
    assert hashes['uniform']==hashes['wake_weighted']
    costs={name:json.loads((budget/name/'cost.json').read_text()) for name in hashes}
    assert costs['uniform'][0]['initial_parameter_sha256']==costs['wake_weighted'][0]['initial_parameter_sha256']
    js(budget/'matching_checks.json',dict(batch_hashes_identical=True,first_initialization_identical=True,parallel_wall_seconds=time.perf_counter()-start,later_initialization='each inherits its own predecessor final weights'))
    scores={name:json.loads((budget/name/'validation_final.json').read_text()) for name in hashes}
    u=scores['uniform'];w=scores['wake_weighted'];gain=1-w['wake']['rmse'][1]/u['wake']['rmse'][1];near=w['near_body']['rmse'][0]/u['near_body']['rmse'][0]-1
    selected='wake_weighted' if gain>=.01 and near<=.02 else 'uniform'
    js(a.out/'selection.json',dict(budget=a.budget,selected=selected,seed=a.seed,wake_v_relative_improvement=gain,near_body_u_relative_change=near,validation_only=True,
         checkpoint_sha256={f'{name}/segment{j}.pt':sha(budget/name/f'segment{j}.pt') for name in hashes for j in [0,1]}))
    print('Parallel pair selected:',a.seed,a.budget,selected,gain,near,flush=True)

if __name__=='__main__':main()
