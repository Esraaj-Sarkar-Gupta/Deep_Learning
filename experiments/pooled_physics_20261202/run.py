"""Matched periodic pooled-model ablation: data only vs spatial continuity."""
from pathlib import Path
import sys,json,copy,time,hashlib,zipfile,argparse
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'sensor_denoising_20261202'
ROOT=HERE.parents[2]
sys.path.insert(0,str(OLD))
import experiment as base
from model import Pooled,smoke

CFG=dict(seed=20261202,steps=3000,batch_size=32,lr=.002,weight_decay=.0001,
         selection_every=100,collocation_per_case=32,wall_per_case=32,
         continuity_weight=.01,wall_weight=0.,physics_seed=8801,threads=4,
         losses='physical masked noisy sensor MSE + 0.01 mean(divergence squared); wall disabled: exact boundary condition not verified',
         selection='minimum frozen noisy cycle-three masked-sensor MSE; earliest minimum including step zero',
         unsteady_momentum=False,physics_selection=False)

def sha(p): return base.sha(p)
def js(p,x): base.js(p,x)

def divergence(uv,q,graph=True):
    # Differentiate physical outputs with respect to raw lab coordinates.
    # The decoder's /6,/1.5 and output scale stay inside the autograd graph.
    gu=torch.autograd.grad(uv[...,0].sum(),q,create_graph=graph,retain_graph=True)[0]
    gv=torch.autograd.grad(uv[...,1].sum(),q,create_graph=graph,retain_graph=True)[0]
    return gu[...,0]+gv[...,1]

def wall_query(phase,theta):
    q=torch.stack((.5*torch.cos(theta),.0625*torch.sin(theta)+.25*torch.sin(phase[:,None])),-1)
    target=torch.zeros_like(q);target[...,1]=torch.cos(phase[:,None])
    return q,target

def verify(model):
    checks=smoke()
    q=torch.tensor([[[.7,.2],[1.,-.4]]],requires_grad=True)
    scaled=q/q.new_tensor([6.,1.5])
    # Manufacture u=x^2, v=-2xy in the scaled-coordinate code path.
    uv=torch.stack(((6*scaled[...,0])**2,-2*(6*scaled[...,0])*(1.5*scaled[...,1])),-1)
    checks['analytic_divergence_max']=float(divergence(uv,q).detach().abs().max())
    assert checks['analytic_divergence_max']<1e-6
    phase=torch.tensor([.2,1.7]);theta=torch.arange(32)[None].expand(2,-1)*(2*torch.pi/32)
    w,target=wall_query(phase,theta)
    level=(w[...,0]/.5)**2+((w[...,1]-.25*torch.sin(phase[:,None]))/.0625)**2
    assert torch.allclose(level,torch.ones_like(level),atol=2e-6)
    dt=1e-3
    finite=(.25*torch.sin(phase+4*dt)-.25*torch.sin(phase-4*dt))/(2*dt)
    assert torch.allclose(finite,target[:,0,1],atol=3e-5)
    checks.update(wall_level_max_error=float((level-1).abs().max()),wall_velocity_fd_max_error=float((finite-target[:,0,1]).abs().max()))
    x=torch.randn(2,48,2);v=torch.randn(2,48,2)
    latent=model.encode(x,v)
    query=torch.randn(2,8,2,requires_grad=True)
    uv=model.decode(query,phase[:,None].expand(2,8),latent[:,None].expand(-1,8,-1))
    d=divergence(uv,query)
    eps=.001;offset=torch.zeros_like(query);offset[...,0]=eps
    with torch.no_grad():
        uplus=model.decode(query+offset,phase[:,None].expand(2,8),latent[:,None].expand(-1,8,-1))[...,0]
        uminus=model.decode(query-offset,phase[:,None].expand(2,8),latent[:,None].expand(-1,8,-1))[...,0]
        offset.zero_();offset[...,1]=eps
        vplus=model.decode(query+offset,phase[:,None].expand(2,8),latent[:,None].expand(-1,8,-1))[...,1]
        vminus=model.decode(query-offset,phase[:,None].expand(2,8),latent[:,None].expand(-1,8,-1))[...,1]
    delta=float((d-(uplus-uminus+vplus-vminus)/(2*eps)).abs().max())
    assert delta<2e-4
    d.square().mean().backward()
    assert model.decoder[0].weight.grad.abs().sum()>0
    assert model.tokens[0].weight.grad.abs().sum()>0
    checks.update(decoder_divergence_fd_max_error=delta,physics_parameter_gradients=True,
                  context_fixed_in_coordinate_derivative=True)
    return checks

def fit(label,initial,tr,dv,xy,out):
    model=copy.deepcopy(initial)
    opt=torch.optim.AdamW(model.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay'])
    batches=torch.Generator().manual_seed(base.CONFIG['batch_seed'])
    physics=torch.Generator().manual_seed(CFG['physics_seed'])
    best=base.noisy_mse(model,dv);step_best=0;state=copy.deepcopy(model.state_dict());rows=[]
    start=time.perf_counter()
    for step in range(1,CFG['steps']+1):
        ix=torch.randint(len(tr[0]),(CFG['batch_size'],),generator=batches)
        x,v,q,y,p=(a[ix] for a in tr)
        latent=model.encode(x,v)
        pred=model.decode(q,p[:,None].expand(q.shape[:2]),latent[:,None].expand(-1,16,-1))
        data=(pred-y).square().mean();dl=wl=torch.tensor(0.)
        if label=='physics':
            ids=torch.randint(len(xy),(len(ix),CFG['collocation_per_case']),generator=physics)
            cq=xy[ids].clone().requires_grad_(True)
            cp=model.decode(cq,p[:,None].expand(cq.shape[:2]),latent[:,None].expand(-1,cq.shape[1],-1))
            dl=divergence(cp,cq).square().mean()
            if CFG['wall_weight']:
                theta=2*torch.pi*torch.rand((len(ix),CFG['wall_per_case']),generator=physics)
                wq,wy=wall_query(p,theta)
                wp=model.decode(wq,p[:,None].expand(wq.shape[:2]),latent[:,None].expand(-1,wq.shape[1],-1))
                wl=(wp-wy).square().mean()
        loss=data+CFG['continuity_weight']*dl+CFG['wall_weight']*wl
        opt.zero_grad();loss.backward();opt.step()
        if step%CFG['selection_every']==0:
            dev=base.noisy_mse(model,dv)
            rows.append(dict(step=step,data_mse=float(data.detach()),continuity_mse=float(dl.detach()),wall_mse=float(wl.detach()),dev_noisy_mse=dev))
            if dev<best:best,step_best,state=dev,step,copy.deepcopy(model.state_dict())
            if step%500==0:print(label,step,dev,flush=True)
    elapsed=time.perf_counter()-start
    model.load_state_dict(state);model.eval()
    torch.save(dict(model=state,config=CFG,variant=label,selected_step=step_best),out/(label+'.pt'))
    base.table(out/(label+'_training.csv'),rows)
    return model,dict(seconds=elapsed,selected_step=step_best,dev_noisy_mse=best,parameters=sum(p.numel() for p in model.parameters()))

def physical_diagnostics(model,test,sensor_xy,xy):
    x,v,_,_,p=base.tensors(test,sensor_xy)
    # Same deterministic points and cases for both models, no target fields.
    g=torch.Generator().manual_seed(9901)
    ids=torch.randint(len(xy),(len(p),32),generator=g)
    cq=torch.from_numpy(xy)[ids].requires_grad_(True)
    with torch.no_grad():latent=model.encode(x,v)
    uv=model.decode(cq,p[:,None].expand(cq.shape[:2]),latent[:,None].expand(-1,32,-1))
    d=divergence(uv,cq,False)
    theta=torch.arange(64)[None].expand(len(p),-1)*2*torch.pi/64
    wq,wy=wall_query(p,theta)
    with torch.no_grad():wp=model.decode(wq,p[:,None].expand(wq.shape[:2]),latent[:,None].expand(-1,64,-1))
    return dict(divergence_rms=float(d.detach().square().mean().sqrt()),prescribed_rigid_wall_mismatch_uv=(wp-wy).square().mean((0,1)).sqrt().tolist(),wall_interpretation='diagnostic only; no-slip condition unverified and not trained',collocation_points=int(ids.numel()))

@torch.inference_mode()
def score(models,test,xy,fields,times,sensors,out):
    held=np.flatnonzero(~np.isin(np.arange(len(xy)),sensors));fxy=xy[held]
    x,v,q,_,p=base.tensors(test,xy[sensors]);row=np.arange(len(p))[:,None]
    frames=np.unique(test['frame']);wrong=frames[(test['frame_slot']+16)%64]
    wrong_all=fields[np.ix_(wrong,sensors)]+test['epsilon']
    wv=torch.from_numpy(wrong_all[row,test['visible']].astype('float32'))
    metrics=base.Metrics();maps=np.zeros((2,len(held),2));timings={}
    for mi,(name,model) in enumerate(models.items()):
        latent=model.encode(x,v);wlatent=model.encode(x,wv)
        hidden=model.decode(q,p[:,None].expand(q.shape[:2]),latent[:,None].expand(-1,16,-1)).numpy()
        wh=model.decode(q,p[:,None].expand(q.shape[:2]),wlatent[:,None].expand(-1,16,-1)).numpy()
        coordinate=torch.from_numpy(fxy)
        for i,frame in enumerate(test['frame']):
            hi=test['hidden'][i];draw=int(test['draw'][i]);slot=int(test['frame_slot'][i])
            true=fields[frame,sensors[hi]]
            masks={'all_hidden':np.ones(16,bool),**{k:v for k,v in base.regions(xy[sensors[hi]],times[frame]).items() if k!='full_field'}}
            for method,pred in [(name,hidden[i]),(name+'_wrong',wh[i])]:
                for region,mask in masks.items():metrics.add('hidden',method,region,'all',pred,true,mask,draw,slot)
            pred=base.full_decode(model,coordinate,p[i],latent[i]);wp=base.full_decode(model,coordinate,p[i],wlatent[i])
            true=fields[frame,held];maps[mi]+=(pred.astype(float)-true)**2
            for method,value in [(name,pred),(name+'_wrong',wp)]:
                for region,mask in base.regions(fxy,times[frame]).items():metrics.add('field',method,region,'all',value,true,mask,draw,slot)
            if (i+1)%40==0:print('Scored',name,i+1,'/320',flush=True)
        samples=[]
        for rep in range(7):
            start=time.perf_counter();z=model.encode(x[:1],v[:1])[0];base.full_decode(model,coordinate,p[0],z)
            if rep>=2:samples.append(1000*(time.perf_counter()-start))
        timings[name]=dict(full_field_median_ms=float(np.median(samples)),nodes=len(held),repeats_ms=samples)
    metrics.save(out);js(out/'inference_time.json',timings)
    delta=np.sqrt(maps[1]/len(p))-np.sqrt(maps[0]/len(p))
    np.savez_compressed(out/'physics_minus_control_map.npz',xy=fxy,rmse_delta=delta)
    base.plot_map(fxy,delta,'data-only control (pooled = physics)',out)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=HERE/'results');a=parser.parse_args()
    out=a.out;out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4)
    old=OLD/'results'
    norm=json.loads((old/'normalization.json').read_text())
    torch.manual_seed(CFG['seed']);initial=Pooled(norm['mean'],norm['scale'])
    js(out/'smoke.json',verify(copy.deepcopy(initial)));js(out/'config.json',CFG)
    banks={label:dict(np.load(old/(label+'_cases.npz'))) for label in ['train','dev','test']}
    protocol=json.loads((old/'protocol.json').read_text());sensors=np.array(protocol['sensor_ids'])
    with np.load(ROOT/'PINN/runs/airfoil_local/prepared.npz') as z:xy=z['xy'];times=z['times']
    tr=base.tensors(banks['train'],xy[sensors]);dv=base.tensors(banks['dev'],xy[sensors])
    # No velocity field is loaded until both checkpoints are locked.
    coords=torch.from_numpy(xy)
    models={};cost={}
    for label in ['data_only','physics']:models[label],cost[label]=fit(label,initial,tr,dv,coords,out)
    js(out/'training_cost.json',cost)
    locks={label:sha(out/(label+'.pt')) for label in models}
    match={label:sha(old/(label+'_cases.npz')) for label in banks}
    old_state=torch.load(old/'pooled.pt',weights_only=False,map_location='cpu')['model']
    delta=max(float((models['data_only'].state_dict()[k]-old_state[k]).abs().max()) for k in old_state)
    js(out/'protocol.json',dict(source_protocol_sha256=sha(old/'protocol.json'),cases_sha256=match,
        original_checkpoint_sha256=sha(old/'pooled.pt'),checkpoint_locks=locks,control_vs_original_max_parameter_delta=delta,
        sensor_ids=sensors.tolist(),same_case=True,dense_targets='final scoring only',physics_coordinates='training fluid crop nodes only; all lie outside swept ellipse',
        physics_time='phase sampled from training cases only',selection=CFG['selection']))
    js(out/'physical_consistency.json',{name:physical_diagnostics(m,banks['test'],xy[sensors],xy) for name,m in models.items()})
    with np.load(ROOT/'PINN/runs/airfoil_local/prepared.npz') as z:fields=z['fields']
    score(models,banks['test'],xy,fields,times,sensors,out)
    for name in models:assert sha(out/(name+'.pt'))==locks[name]
    js(out/'final_checks.json',dict(checkpoints_unchanged=True,shared_cases=True,completed=True))
    print('Completed matched physics pilot',flush=True)

if __name__=='__main__':main()
