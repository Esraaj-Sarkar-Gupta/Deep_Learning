"""Conditional replication at the selected budget with a fresh recorded seed."""
import argparse,json,os
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from train import fit_pair,js
p=argparse.ArgumentParser();p.add_argument('--payload',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--budget',type=int,required=True);p.add_argument('--device',default='cpu');a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
cfg=dict(seed=a.seed,device=a.device,replication=True,budget=a.budget,momentum_strength=3.)
js(a.out/'config.json',cfg)
obs=dict(np.load(a.payload/'observations.npz'));val=dict(np.load(a.payload/'validation.npz'));manifest=json.loads((a.payload/'paper_manifest.json').read_text())
scores,_=fit_pair(a.budget,a.out,obs,manifest,val,torch.device(a.device),cfg)
u=scores['uniform'];w=scores['wake_weighted'];gain=1-w['wake']['rmse'][1]/u['wake']['rmse'][1];near=w['near_body']['rmse'][0]/u['near_body']['rmse'][0]-1
js(a.out/'replication.json',dict(seed=a.seed,budget=a.budget,wake_v_relative_improvement=gain,near_body_u_relative_change=near,passes=gain>=.01 and near<=.02))
