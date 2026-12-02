"""Evaluate locked paired checkpoints without fitting or selecting anything."""
import argparse,json
import numpy as np
import torch
from run import HERE,OLD,ROOT,Pooled,base,score,sha,js,physical_diagnostics

p=argparse.ArgumentParser()
p.add_argument('--checkpoints',type=type(HERE),default=HERE/'results')
p.add_argument('--out',type=type(HERE),required=True)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4)
norm=json.loads((OLD/'results/normalization.json').read_text())
models={};locks={}
for name in ['data_only','physics']:
    path=a.checkpoints/(name+'.pt');locks[name]=sha(path)
    model=Pooled(norm['mean'],norm['scale'])
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'])
    models[name]=model.eval()
test=dict(np.load(OLD/'results/test_cases.npz'))
protocol=json.loads((OLD/'results/protocol.json').read_text());sensors=np.array(protocol['sensor_ids'])
with np.load(ROOT/'PINN/runs/airfoil_local/prepared.npz') as z:
    xy=z['xy'];times=z['times'];fields=z['fields']
js(a.out/'physical_consistency.json',{n:physical_diagnostics(m,test,xy[sensors],xy) for n,m in models.items()})
score(models,test,xy,fields,times,sensors,a.out)
for name in models:assert sha(a.checkpoints/(name+'.pt'))==locks[name]
js(a.out/'final_checks.json',dict(checkpoints_unchanged=True,checkpoint_sha256=locks,completed=True))
