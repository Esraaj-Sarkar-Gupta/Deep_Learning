"""Matched CPU parallel pair; final weights only, validation guard before test."""
import argparse,json,multiprocessing,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from train import fit_pair,js,sha
HERE=Path(__file__).resolve().parent
PAYLOAD=HERE.parent/'regional_momentum_20261202/payload'

def worker(label,root,cfg):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    obs=dict(np.load(PAYLOAD/'observations.npz'));val=dict(np.load(PAYLOAD/'validation.npz'))
    manifest=json.loads((PAYLOAD/'paper_manifest.json').read_text())
    fit_pair(12000,root,obs,manifest,val,torch.device('cpu'),cfg,only_variant=label)

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=20261202);a=p.parse_args()
    root=HERE/f'seed_{a.seed}';root.mkdir(exist_ok=False)
    cfg=dict(seed=a.seed,budget=12000,updates_per_segment=6000,rank=16,decoder_width=32,
        base_trainable=True,initialization='matched fresh base; decoder temporal output zero',
        transfer='all parameters from own preceding final checkpoint; new segment normalization buffers',
        observation_task='five 4x-coarsened bulk fields, not the separate 64-sensor task',
        observation_frames=[0,32,64,96,128],physics_loss_weight=.01,gauge_weight=.01,
        batch_sizes=dict(bulk=256,inlet=64,wall=64,fluid=64),
        lr=[.001,.0005,.0001],lr_steps_per_segment=[2000,2000,2000],
        checkpoint_selection='final 6000-step weights per segment; no early stopping',
        guard='wake v >=1% improvement; near_body and transition u AND v each <=2% degradation',
        gate='S((x-.8)/.4) * [1-S((abs(y-.25*sin(4*t))-.6)/.3)], S clipped quintic',
        correction='sum 16 body-relative spatial vector modes times local-time/phase coefficients / sqrt(16)',
        physics='combined output; raw Eulerian derivatives through motion, normalization, gate, and both networks',
        observations_sha256=sha(PAYLOAD/'observations.npz'),validation_sha256=sha(PAYLOAD/'validation.npz'),
        device='cpu',threads_per_model=4,torch=torch.__version__,numpy=np.__version__)
    js(root/'config.json',cfg);(root/'budget_12000').mkdir();start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs=[pool.submit(worker,label,root,cfg) for label in ['uniform','gated']]
        for job in jobs:job.result()
    budget=root/'budget_12000'
    hashes={k:json.loads((budget/k/'batch_hashes.json').read_text()) for k in ['uniform','gated']}
    assert hashes['uniform']==hashes['gated']
    costs={k:json.loads((budget/k/'cost.json').read_text()) for k in hashes}
    assert costs['uniform'][0]['initial_parameter_sha256']==costs['gated'][0]['initial_parameter_sha256']
    js(root/'matching.json',dict(batch_hashes_identical=True,first_base_initialization_identical=True,
        seconds_parallel_pair=time.perf_counter()-start,hashes=hashes))
    scores={k:json.loads((budget/k/'validation_final.json').read_text()) for k in hashes}
    gain=1-scores['gated']['wake']['rmse'][1]/scores['uniform']['wake']['rmse'][1]
    changes={f'{r}_{c}':scores['gated'][r]['rmse'][i]/scores['uniform'][r]['rmse'][i]-1
        for r in ['near_body','transition'] for i,c in enumerate('uv')}
    passed=gain>=.01 and all(v<=.02 for v in changes.values())
    js(root/'selection.json',dict(passed=passed,selected='gated' if passed else 'uniform',
        wake_v_improvement=gain,relative_guard_changes=changes,
        checkpoint_sha256={f'{k}/segment{j}.pt':sha(budget/k/f'segment{j}.pt') for k in hashes for j in [0,1]}))
    print('VALIDATION DECISION',passed,gain,changes,flush=True)

if __name__=='__main__':main()
