"""Matched M2 TD+TL regional momentum ablation; validation-only decisions."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,copy,csv,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from paper_model import MBPINN,residual,surface,fluid
from regions import masks
from model import build

HERE=Path(__file__).resolve().parent
def js(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def csvwrite(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def make_batch(obs,manifest,interval,rng,cfg):
    lo,hi=interval;times=obs['times'];valid=np.flatnonzero((times>=lo-1e-8)&(times<=hi+1e-8))
    fi=rng.choice(valid,256);si=rng.integers(len(obs['xy']),size=256)
    bq=np.column_stack([obs['xy'][si],times[fi]]);by=obs['velocity'][fi,si]
    fi=rng.choice(valid,64);si=rng.choice(obs['inlet_local'],64)
    iq=np.column_stack([obs['xy'][si],times[fi]]);iy=obs['velocity'][fi,si]
    pt=np.array(manifest['physics_times']);pt=pt[(pt>=lo-1e-8)&(pt<=hi+1e-8)]
    wt=rng.choice(pt,64);angle=rng.uniform(0,2*np.pi,64)
    # Construct boundaries in NumPy so byte-level batch hashes can be compared.
    wq=np.column_stack([.5*np.cos(angle),.0625*np.sin(angle)+.25*np.sin(4*wt),wt])
    wy=np.column_stack([np.zeros(64),np.cos(4*wt)])
    pieces=[];n=0
    while n<64:
        q=np.column_stack([rng.uniform(-1.5,6,64),rng.uniform(-1.5,1.5,64),rng.choice(pt,64)])
        keep=(q[:,0]/.51)**2+((q[:,1]-.25*np.sin(4*q[:,2]))/.0725)**2>1
        q=q[keep];pieces.append(q);n+=len(q)
    fq=np.concatenate(pieces)[:64]
    gq=np.column_stack([np.full(64,6.),np.full(64,1.5),wt])
    return [np.asarray(a,dtype=np.float32) for a in [bq,by,iq,iy,wq,wy,fq,gq]]

def objective(model,batch,strength):
    bq,by,iq,iy,wq,wy,fq,gq=batch
    bulk=(model(bq)[:,:2]-by).square().sum(1).mean()
    inlet=(model(iq)[:,:2]-iy).square().sum(1).mean()
    wall=(model(wq)[:,:2]-wy).square().sum(1).mean()
    r=residual(model,fq,300)
    w=torch.ones(len(fq),device=fq.device)
    con=r[:,0].square().mean();mx=(w*r[:,1].square()).mean();my=(w*r[:,2].square()).mean()
    gauge=model(gq)[:,2].square().mean()
    loss=bulk+inlet+wall+.01*(con+mx+my)+.01*gauge
    return loss,dict(bulk=bulk,inlet=inlet,wall=wall,continuity=con,mx=mx,my=my,gauge=gauge,
        momentum_weight_mean=w.mean(),momentum_weight_max=w.max(),momentum_weight_min=w.min())

@torch.no_grad()
def validation(models,val,device):
    # Same physical cycle-three truth is queried at equivalent phases in each slab.
    xy=val['xy'];truth=val['truth'];actual=val['actual_times'];sums={};energies={};counts={}
    for segment,model in enumerate(models):
        qt=val['query_times'][segment]
        for k,t in enumerate(qt):
            q=torch.tensor(np.column_stack([xy,np.full(len(xy),t)]),dtype=torch.float32,device=device)
            pred=torch.cat([model(c) for c in q.split(8192)]).cpu().numpy()[:,:2]
            error=(pred.astype(float)-truth[k])**2
            for region,mask in masks(xy,actual[k]).items():
                sums[region]=sums.get(region,np.zeros(2))+error[mask].sum(0)
                energies[region]=energies.get(region,np.zeros(2))+(truth[k,mask].astype(float)**2).sum(0)
                counts[region]=counts.get(region,0)+int(mask.sum())
    out={r:dict(rmse=np.sqrt(sums[r]/counts[r]).tolist(),l2_pct=(100*np.sqrt(sums[r]/energies[r])).tolist(),points=counts[r]) for r in sums}
    # Predeclared joint criterion for trend monitoring; does not train on val.
    out['selection_score']=.5*((out['near_body']['l2_pct'][0]/100)**2+(out['wake']['l2_pct'][1]/100)**2)
    return out

def fit_pair(total,root,obs,manifest,val,device,cfg,only_variant=None):
    budget=root/f'budget_{total}';budget.mkdir(exist_ok=only_variant is not None)
    allstats={};histories={};final_scores={};edges=manifest['segment_edges']
    for label,strength in [('uniform',0.),('gated',0.)]:
        if only_variant is not None and label!=only_variant:continue
        out=budget/label;out.mkdir();torch.manual_seed(cfg['seed']);rng=np.random.default_rng(cfg['seed'])
        previous=None;models=[];rows=[];devrows=[];hashes=[];stats=[]
        for j in range(2):
            interval=edges[j:j+2];model=build(label,[[-1.5,-1.5,interval[0]],[6,1.5,interval[1]]]).to(device)
            if previous is not None:
                for p,q in zip(model.parameters(),previous.parameters()):p.data.copy_(q.data)
            init_hash=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in (model.base.parameters() if label=='gated' else model.parameters()))).hexdigest()
            optimizer=torch.optim.Adam(model.parameters(),lr=.001);steps=total//2
            batch_hash=hashlib.sha256();start=time.perf_counter()
            for step in range(steps):
                lr=[.001,.0005,.0001][min(2,3*step//steps)]
                for group in optimizer.param_groups:group['lr']=lr
                batch=make_batch(obs,manifest,interval,rng,cfg)
                for x in batch:batch_hash.update(x.tobytes())
                tensors=[torch.tensor(x,device=device) for x in batch]
                loss,terms=objective(model,tensors,strength)
                optimizer.zero_grad();loss.backward();optimizer.step()
                if (step+1)%400==0 or step==0:
                    row=dict(segment=j,step=step+1,total_update=j*steps+step+1,lr=lr,total=float(loss.detach()),**{k:float(v.detach()) for k,v in terms.items()});rows.append(row)
                    print(total,label,j,step+1,row['total'],flush=True)
                    if j==1 and (step+1)%400==0:
                        score=validation([models[0],model],val,device)
                        csvwrite(out/'losses.csv',rows)
                        devrows.append(dict(total_update=j*steps+step+1,score=score['selection_score'],wake_v_rmse=score['wake']['rmse'][1],near_body_u_rmse=score['near_body']['rmse'][0],details=score))
                        js(out/'validation_history.json',devrows)
                if (step+1)%400==0:
                    torch.save(dict(state=model.state_dict(),bounds=model.bounds.cpu().tolist(),total=total,segment=j,step=step+1,config=cfg,variant=label),out/f'segment{j}_latest.pt')
            if device.type=='cuda':torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            torch.save(dict(state=model.state_dict(),bounds=model.bounds.cpu().tolist(),total=total,segment=j,step=steps,config=cfg,variant=label),out/f'segment{j}.pt')
            models.append(model.eval());previous=model
            hashes.append(batch_hash.hexdigest());stats.append(dict(segment=j,updates=steps,seconds_including_validation=elapsed,initial_parameter_sha256=init_hash))
        score=validation(models,val,device);final_scores[label]=score
        js(out/'validation_final.json',score);csvwrite(out/'losses.csv',rows);js(out/'batch_hashes.json',hashes);js(out/'cost.json',stats)
        allstats[label]=stats;histories[label]=devrows
    if only_variant is not None:return final_scores,histories
