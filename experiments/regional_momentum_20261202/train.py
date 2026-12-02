"""Matched M2 TD+TL regional momentum ablation; validation-only decisions."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,copy,csv,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from paper_model import MBPINN,residual,surface,fluid
from regions import masks,momentum_weights,wake_gate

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
    w=momentum_weights(fq,strength)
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

def smoke(out,obs,manifest,device):
    torch.manual_seed(20261202);m=MBPINN([[-1.5,-1.5,manifest['segment_edges'][0]],[6,1.5,manifest['segment_edges'][1]]]).to(device)
    batch=make_batch(obs,manifest,manifest['segment_edges'][:2],np.random.default_rng(20261202),{})
    tensors=lambda:[torch.tensor(a,device=device) for a in batch]
    a=copy.deepcopy(m);b=copy.deepcopy(m)
    l1,_=objective(a,tensors(),0.);l1.backward()
    l2,_=objective(b,tensors(),0.);l2.backward()
    delta=max(float((p.grad-q.grad).abs().max()) for p,q in zip(a.parameters(),b.parameters()))
    print('GPU/CPU identical-objective gradient max delta:',delta,flush=True)
    assert all(torch.allclose(p.grad,q.grad,atol=2e-6,rtol=2e-5) for p,q in zip(a.parameters(),b.parameters()))
    q=torch.tensor(batch[6],device=device);w=momentum_weights(q,3.)
    assert abs(float(w.mean())-1)<2e-7
    assert fluid(q,.0).all()
    weighted=copy.deepcopy(m);loss,terms=objective(weighted,tensors(),3.);loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in weighted.parameters())
    for key in ['bulk','inlet','wall','continuity','gauge']:
        _,baseline=objective(m,tensors(),0.)
        assert torch.allclose(baseline[key],terms[key],atol=2e-6,rtol=2e-5)
    g=torch.tensor([[-1.,0.,37.],[.5,0.,37.],[.8,0.,37.],[1.,.9,37.]],device=device)
    assert torch.allclose(wake_gate(g),torch.tensor([0.,0.,1.,0.],device=device),atol=1e-5)
    js(out/'smoke.json',dict(zero_weight_gradient_max_delta=delta,gradient_atol=2e-6,gradient_rtol=2e-5,mean_weight=float(w.mean()),weight_min=float(w.min()),weight_max=float(w.max()),nonmomentum_losses_equal_within_float32_tolerance=True,solid_exclusion=True,finite_gradients=True))

def fit_pair(total,root,obs,manifest,val,device,cfg,only_variant=None):
    budget=root/f'budget_{total}';budget.mkdir(exist_ok=only_variant is not None)
    allstats={};histories={};final_scores={};edges=manifest['segment_edges']
    for label,strength in [('uniform',0.),('wake_weighted',3.)]:
        if only_variant is not None and label!=only_variant:continue
        out=budget/label;out.mkdir();torch.manual_seed(cfg['seed']);rng=np.random.default_rng(cfg['seed'])
        previous=None;models=[];rows=[];devrows=[];hashes=[];stats=[]
        for j in range(2):
            interval=edges[j:j+2];model=MBPINN([[-1.5,-1.5,interval[0]],[6,1.5,interval[1]]]).to(device)
            if previous is not None:
                for p,q in zip(model.parameters(),previous.parameters()):p.data.copy_(q.data)
            init_hash=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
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
                        devrows.append(dict(total_update=j*steps+step+1,score=score['selection_score'],wake_v_rmse=score['wake']['rmse'][1],near_body_u_rmse=score['near_body']['rmse'][0],details=score))
                        js(out/'validation_history.json',devrows)
                if (step+1)%400==0:
                    torch.save(dict(state=model.state_dict(),bounds=model.bounds.cpu().tolist(),total=total,segment=j,step=step+1,config=cfg),out/f'segment{j}_latest.pt')
            if device.type=='cuda':torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            torch.save(dict(state=model.state_dict(),bounds=model.bounds.cpu().tolist(),total=total,segment=j,step=steps,config=cfg),out/f'segment{j}.pt')
            models.append(model.eval());previous=model
            hashes.append(batch_hash.hexdigest());stats.append(dict(segment=j,updates=steps,seconds_including_validation=elapsed,initial_parameter_sha256=init_hash))
        score=validation(models,val,device);final_scores[label]=score
        js(out/'validation_final.json',score);csvwrite(out/'losses.csv',rows);js(out/'batch_hashes.json',hashes);js(out/'cost.json',stats)
        allstats[label]=stats;histories[label]=devrows
    if only_variant is not None:return final_scores,histories
    a=json.loads((budget/'uniform/batch_hashes.json').read_text());b=json.loads((budget/'wake_weighted/batch_hashes.json').read_text());assert a==b
    # First subnetworks have identical initialization; later start from their own
    # preceding final weights as TD+TL requires. Those inherited weights may differ.
    assert allstats['uniform'][0]['initial_parameter_sha256']==allstats['wake_weighted'][0]['initial_parameter_sha256']
    js(budget/'matching_checks.json',dict(batch_hashes_identical=True,first_initialization_identical=True,later_initialization='each model inherits its own preceding final weights; forcing identical later weights would break TD+TL'))
    return final_scores,histories

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--payload',type=Path,default=HERE/'payload');parser.add_argument('--out',type=Path,default=HERE/'runs');parser.add_argument('--device',default='cpu');parser.add_argument('--smoke-only',action='store_true');a=parser.parse_args()
    out=a.out;out.mkdir(parents=True,exist_ok=False);device=torch.device(a.device);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    obs=dict(np.load(a.payload/'observations.npz'));val=dict(np.load(a.payload/'validation.npz'));manifest=json.loads((a.payload/'paper_manifest.json').read_text())
    cfg=dict(seed=20261202,budgets=[4800,12000],momentum_strength=3.,normalization='per batch arithmetic mean of raw weights; exactly mean 1',
             extension='if either model has negative log-score slope exceeding 0.5% per validation check over its last three 4800-budget checks',
             variant_selection='weighted wake-v RMSE at least 1% lower and near-body-u RMSE no more than 2% higher than uniform on final-budget validation',
             long_run='fresh matched rerun at 12000 from original initialization; preserves valid transfer of final first-segment weights instead of continuing a stale second-segment lineage',
             device=str(device),torch=torch.__version__,numpy=np.__version__,observations_sha256=sha(a.payload/'observations.npz'),validation_sha256=sha(a.payload/'validation.npz'))
    js(out/'config.json',cfg);smoke(out,obs,manifest,device)
    if a.smoke_only:return
    scores,hist=fit_pair(4800,out,obs,manifest,val,device,cfg)
    trends={k:float(np.polyfit(np.arange(3),np.log([v['score'] for v in h[-3:]]),1)[0]) for k,h in hist.items()}
    extend=any(v<-.005 for v in trends.values());js(out/'extension_decision.json',dict(extend=extend,log_score_slopes=trends,test_access=False))
    budget=4800
    if extend:scores,hist=fit_pair(12000,out,obs,manifest,val,device,cfg);budget=12000
    u=scores['uniform'];w=scores['wake_weighted']
    gain=1-w['wake']['rmse'][1]/u['wake']['rmse'][1];near=w['near_body']['rmse'][0]/u['near_body']['rmse'][0]-1
    selected='wake_weighted' if gain>=.01 and near<=.02 else 'uniform'
    js(out/'selection.json',dict(budget=budget,selected=selected,wake_v_relative_improvement=gain,near_body_u_relative_change=near,validation_only=True,
        checkpoint_sha256={f'{v}/segment{j}.pt':sha(out/f'budget_{budget}'/v/f'segment{j}.pt') for v in ['uniform','wake_weighted'] for j in [0,1]}))
    print('Selection:',budget,selected,gain,near,flush=True)

if __name__=='__main__':main()
