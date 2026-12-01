"""Shared sensor-observation encoder and physics-informed field decoder."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from generalized_PINN import train as base


class SensorObservationPINN(nn.Module):
    """Set encoder over sensor records, followed by a conditioned velocity decoder."""
    def __init__(self, width: int, heads: int = 4):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by attention heads")
        self.token = nn.Sequential(nn.Linear(5, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh())
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, batch_first=True, norm_first=True, activation="gelu")
        self.sensor_mixer = nn.TransformerEncoder(layer, num_layers=2)
        self.pool_query = nn.Parameter(torch.zeros(1, 1, width))
        self.pool = nn.MultiheadAttention(width, heads, batch_first=True)
        self.decoder = nn.Sequential(
            nn.Linear(width + base.FEATURE_SIZE, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, 2),
        )

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.sensor_mixer(self.token(tokens))
        q = self.pool_query.expand(tokens.shape[0], -1, -1)
        z, _ = self.pool(q, h, h, need_weights=False)
        return z[:, 0]

    def forward(self, query: torch.Tensor, meta: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat((base.feature_map(query, meta), latent), dim=-1))


def grad(value: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(value, q, torch.ones_like(value), create_graph=True, retain_graph=True)[0]


def residuals(model: SensorObservationPINN, q: torch.Tensor, meta: torch.Tensor, z: torch.Tensor, re: float):
    q = q.detach().requires_grad_(True)
    uv = model(q, meta, z)
    u, v = uv[:, :1], uv[:, 1:2]
    gu, gv = grad(u, q), grad(v, q)
    omega = gv[:, :1] - gu[:, 1:2]
    gw = grad(omega, q)
    lap = grad(gw[:, :1], q)[:, :1] + grad(gw[:, 1:2], q)[:, 1:2]
    continuity = gu[:, :1] + gv[:, 1:2]
    transport = gw[:, 2:3] + u * gw[:, :1] + v * gw[:, 1:2] - lap / re
    return continuity, transport


def choose_sensors(case, count: int) -> np.ndarray:
    return base.farthest_sensors(case.xy, count)


def make_tokens(case, sensors, center_ti, excluded_slots, offsets, noise_sigma, velocity_rms, rng, device):
    ids = []
    times = []
    for off in offsets:
        ti = center_ti + off
        if ti < 0 or ti >= len(case.times):
            continue
        slots = np.arange(len(sensors))
        if ti == center_ti:
            slots = slots[~np.isin(slots, excluded_slots)]
        if len(slots):
            spatially_fluid = base.body_level(case.xy[sensors[slots]], case.times[ti], case) >= 1.0 - 1e-5
            slots = slots[spatially_fluid]
        if len(slots):
            ids.extend(sensors[slots].tolist())
            times.extend([ti] * len(slots))
    ids = np.asarray(ids, dtype=np.int64)
    times = np.asarray(times, dtype=np.int64)
    xy = case.xy[ids]
    uvs = case.uv[times, ids].copy()
    if noise_sigma.any():
        uvs += rng.normal(0, noise_sigma, uvs.shape).astype(np.float32)
    xmin, xmax, ymin, ymax = case.bounds
    span_t = max(float(case.times[-1] - case.times[0]), 1e-9)
    tokens = np.column_stack(((xy[:, 0]-(xmin+xmax)/2)/max((xmax-xmin)/2,1e-6),
                              (xy[:, 1]-(ymin+ymax)/2)/max((ymax-ymin)/2,1e-6),
                              (case.times[times]-case.times[center_ti])/span_t,
                              uvs[:, 0]/max(float(velocity_rms[0]),1e-6),
                              uvs[:, 1]/max(float(velocity_rms[1]),1e-6)))
    return torch.as_tensor(tokens[None], dtype=torch.float32, device=device)


def run(case_name: str, argv=None):
    parser = argparse.ArgumentParser(description=f"Train sensor-observation encoder PINN on {case_name} data")
    parser.add_argument("--data", type=Path, default=(ROOT/"Data/prepared/cylinder_crop.npz") if case_name=="cylinder" else (ROOT/"proprietary_data/300_1pt0"))
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).parent/"runs"/case_name)
    parser.add_argument("--steps", type=int, default=5000); parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--batch", type=int, default=64); parser.add_argument("--sensors", type=int, default=64)
    parser.add_argument("--context-radius", type=int, default=2); parser.add_argument("--mask-fraction", type=float, default=.2)
    parser.add_argument("--collocation", type=int, default=64); parser.add_argument("--boundary", type=int, default=64)
    parser.add_argument("--physics-weight", type=float, default=1.); parser.add_argument("--boundary-weight", type=float, default=1.)
    parser.add_argument("--noise-level", type=float, default=0.); parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto","cpu","cuda"), default="auto")
    args=parser.parse_args(argv)
    torch.manual_seed(args.seed); rng=np.random.default_rng(args.seed)
    device=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device)
    if case_name=="cylinder":
        case=base.read_cylinder(args.data,.5,(0.,0.))
    else:
        case=base.read_airfoil(args.data,300.,.0002,4.,.25,0.,0.,(.5,.0625),(-1.5,6.,-1.5,1.5))
    sensors=choose_sensors(case,args.sensors)
    valid=base.body_level(case.xy[sensors][None],case.times[:,None],case)>=1.-1e-5
    velocity_sum=np.zeros(2,dtype=np.float64)
    for frame in case.uv:
        velocity_sum += np.square(frame.astype(np.float64)).sum(axis=0)
    rms=np.sqrt(velocity_sum/(len(case.times)*len(case.xy))); sigma=args.noise_level*rms
    model=SensorObservationPINN(args.width).to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    args.run_dir.mkdir(parents=True,exist_ok=True); started=time.perf_counter()
    for step in range(1,args.steps+1):
        ti=int(rng.integers(len(case.times)))
        sensor_slots=np.flatnonzero(valid[ti])
        if len(sensor_slots)<2: continue
        nmask=max(1,min(len(sensor_slots)-1,int(round(args.mask_fraction*len(sensor_slots)))))
        masked=rng.choice(sensor_slots,size=nmask,replace=False)
        offsets=range(-args.context_radius,args.context_radius+1)
        tokens=make_tokens(case,sensors,ti,masked,offsets,sigma,rms,rng,device)
        z=model.encode(tokens)
        target_slots=rng.choice(masked,size=min(args.batch,len(masked)),replace=len(masked)<args.batch)
        node_ids=sensors[target_slots]
        q_np=np.column_stack((case.xy[node_ids],np.full(len(node_ids),case.times[ti]))).astype(np.float32)
        y=case.uv[ti,node_ids].copy()
        if args.noise_level: y+=rng.normal(0,sigma,y.shape).astype(np.float32)
        q=torch.as_tensor(q_np,device=device); meta=base.meta_tensor(case,len(q),device); zq=z.expand(len(q),-1)
        left=max(0,ti-args.context_radius); right=min(len(case.times)-1,ti+args.context_radius)
        span=max(float(case.times[-1]-case.times[0]),1e-9)
        tau_range=(2*(case.times[left]-case.times[0])/span-1,2*(case.times[right]-case.times[0])/span-1)
        col=base.sample_collocation(case,args.collocation,tau_range,rng)
        cq=torch.as_tensor(col,device=device); cm=base.meta_tensor(case,len(cq),device); cz=z.expand(len(cq),-1)
        b_np,b_y=base.sample_boundary(case,args.boundary,tau_range,rng)
        bq=torch.as_tensor(b_np,device=device); bm=base.meta_tensor(case,len(bq),device); bz=z.expand(len(bq),-1)
        target=torch.as_tensor(y,dtype=torch.float32,device=device); by=torch.as_tensor(b_y,dtype=torch.float32,device=device)
        opt.zero_grad(set_to_none=True)
        data_loss=((model(q,meta,zq)-target)**2).mean()
        rc,rw=residuals(model,cq,cm,cz,case.reynolds)
        wall_loss=((model(bq,bm,bz)-by)**2).mean()
        loss=data_loss+args.physics_weight*(rc.square().mean()+rw.square().mean())+args.boundary_weight*wall_loss
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
        if step%100==0: print(f"{case_name} step {step}/{args.steps} loss={loss.item():.5g}",flush=True)
    model.eval()
    held=np.ones(len(case.xy),dtype=bool); held[sensors]=False
    eval_nodes=np.flatnonzero(held)
    eval_nodes=rng.choice(eval_nodes,size=min(2048,len(eval_nodes)),replace=False)
    eval_times=np.unique(np.linspace(0,len(case.times)-1,min(8,len(case.times)),dtype=int))
    pred_parts=[]; truth_parts=[]
    with torch.no_grad():
        for eval_ti in eval_times:
            fluid=base.body_level(case.xy[eval_nodes],case.times[eval_ti],case)>=1.-1e-5
            ids=eval_nodes[fluid]
            if not len(ids): continue
            context=make_tokens(case,sensors,int(eval_ti),[],range(-args.context_radius,args.context_radius+1),sigma,rms,rng,device)
            latent=model.encode(context)
            qnp=np.column_stack((case.xy[ids],np.full(len(ids),case.times[eval_ti]))).astype(np.float32)
            q=torch.as_tensor(qnp,device=device); meta=base.meta_tensor(case,len(q),device)
            pred_parts.append(model(q,meta,latent.expand(len(q),-1)).cpu().numpy())
            truth_parts.append(case.uv[eval_ti,ids])
    if not pred_parts:
        raise RuntimeError("Evaluation found no fluid-side held-out points")
    pred=np.concatenate(pred_parts); truth=np.concatenate(truth_parts); error=pred-truth
    rmse=np.sqrt(np.mean(error**2,axis=0)); ref=np.sqrt(np.mean(truth**2,axis=0))
    torch.save({"model":model.state_dict(),"width":args.width,"case":case_name,"seed":args.seed,"noise_level":args.noise_level},args.run_dir/"checkpoint.pt")
    summary={"case":case_name,"steps":args.steps,"elapsed_seconds":time.perf_counter()-started,"sensor_count":len(sensors),"masked_sensor_training":True,"noise_level":args.noise_level,"outputs":["u","v"],"eval_times":case.times[eval_times].tolist(),"eval_points":int(len(truth)),"rmse_uv":rmse.tolist(),"relative_l2_percent_uv":(100*rmse/np.maximum(ref,1e-12)).tolist()}
    (args.run_dir/"metrics.json").write_text(json.dumps(summary,indent=2))
    print(f"Saved {args.run_dir/'checkpoint.pt'}",flush=True)
