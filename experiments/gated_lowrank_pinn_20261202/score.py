"""Validation diagnostics first; reserved-frame scoring only after a saved lock."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evaluation import paper_load,infer,interp,metrics
from model import gate
from paper_model import residual,fluid,routes,surface
from regions import masks
from train import js,sha,csvwrite
from run import HERE,PAYLOAD
ROOT=HERE.parents[2]

def diagnostics(nets,val,manifest,out):
    rng=np.random.default_rng(9307);edges=manifest['segment_edges']
    q=torch.tensor(np.column_stack([rng.uniform(-1.5,6,2048),rng.uniform(-1.5,1.5,2048),rng.uniform(edges[0],edges[-1],2048)]),dtype=torch.float32)
    q=q[fluid(q,.01)];branch=routes(q[:,2],edges);result={}
    for name,models in nets.items():
        rr=torch.empty((len(q),3))
        for j,m in enumerate(models):
            keep=branch==j
            rr[keep]=torch.cat([residual(m,c.clone()).detach() for c in q[keep].split(128)])
        wall=[]
        with torch.no_grad():
            for j,m in enumerate(models):
                t=torch.tensor(np.repeat(val['query_times'][j],64),dtype=torch.float32)
                theta=torch.tensor(np.tile(np.arange(64)*2*np.pi/64,len(val['actual_times'])),dtype=torch.float32)
                wq,wy=surface(t,theta);wall.append(m(wq)[:,:2]-wy)
            iq=torch.tensor(np.column_stack([val['xy'],np.full(len(val['xy']),edges[1])]),dtype=torch.float32)
            jump=(models[1](iq)-models[0](iq)).square().mean(0).sqrt().tolist()
        result[name]=dict(residual_rms_c_mx_my=rr.square().mean(0).sqrt().tolist(),
            analytic_wall_rmse_uv=torch.cat(wall).square().mean(0).sqrt().tolist(),interface_jump_rmse_uvp=jump)
    js(out/'constraints.json',dict(models=result,fluid_points=len(q),seed=9307,pressure_reference_available=False))

def development(root):
    config=json.loads((root/'config.json').read_text())
    for name in ['observations','validation']:
        assert sha(PAYLOAD/f'{name}.npz')==config[f'{name}_sha256']
    out=root/'validation';out.mkdir(exist_ok=False)
    val=dict(np.load(PAYLOAD/'validation.npz'));obs=dict(np.load(PAYLOAD/'observations.npz'))
    manifest=json.loads((PAYLOAD/'paper_manifest.json').read_text());edges=manifest['segment_edges']
    pred={'interpolation':interp(obs['xy'],obs['velocity'],obs['times'],val['xy'],val['query_times'])}
    nets={name:paper_load(root/'budget_12000'/name,new=True) for name in ['uniform','gated']}
    for name,models in nets.items():pred[name]=np.array([infer(models,val['xy'],ts,edges) for ts in val['query_times']])
    metrics(pred,val['truth'],val['xy'],val['actual_times'],out)
    diagnostics(nets,val,manifest,out)
    # Separate direct output protection from base drift, including after TD+TL.
    drift=[];timing={}
    with torch.no_grad():
        for j,(u,g) in enumerate(zip(nets['uniform'],nets['gated'])):
            maximum=0.;sums=np.zeros(2);count=0;support=0;transition=0;n=0
            for k,t in enumerate(val['query_times'][j]):
                q=torch.tensor(np.column_stack([val['xy'],np.full(len(val['xy']),t)]),dtype=torch.float32)
                mask=masks(val['xy'],val['actual_times'][k])['near_body']
                direct=g.correction(q).numpy();maximum=max(maximum,float(abs(direct[mask]).max()))
                d=(g.base(q)[:,:2]-u(q)[:,:2]).numpy().astype(float)
                sums+=(d[mask]**2).sum(0);count+=int(mask.sum());a=gate(q)
                support+=int((a>0).sum());transition+=int(((a>0)&(a<1)).sum());n+=len(q)
            assert maximum==0
            drift.append(dict(segment=j,near_body_direct_correction_max=maximum,
                near_body_base_change_rms=np.sqrt(sums/count).tolist(),support_fraction=support/n,transition_fraction=transition/n))
        # Warm cache, same 8192 coordinates/frame/chunk, five timed repetitions.
        q=torch.tensor(np.column_stack([val['xy'],np.full(len(val['xy']),val['query_times'][0,0])]),dtype=torch.float32)
        for name,models in nets.items():
            m=models[0];m(q);times=[]
            for _ in range(5):
                start=time.perf_counter();m(q);times.append(time.perf_counter()-start)
            timing[name]=dict(params_per_segment=sum(p.numel() for p in m.parameters()),
                total_parameters=sum(p.numel() for net in models for p in net.parameters()),
                float32_parameter_bytes=4*sum(p.numel() for net in models for p in net.parameters()),
                checkpoint_bytes=sum((root/'budget_12000'/name/f'segment{j}.pt').stat().st_size for j in [0,1]),
                median_seconds_8192_nodes=float(np.median(times)),threads=4)
    js(out/'base_drift.json',drift);js(out/'cost.json',timing)
    np.savez_compressed(out/'predictions.npz',**pred,truth=val['truth'],xy=val['xy'],actual_times=val['actual_times'])
    # Predeclared first validation frame (frame 129), first folded segment view.
    picture(pred,val,out)
    histories={name:json.loads((root/'budget_12000'/name/'validation_history.json').read_text()) for name in nets}
    fig,axs=plt.subplots(1,3,figsize=(13,3.6),layout='constrained')
    for name,h in histories.items():
        for ax,region,c in zip(axs,['wake','near_body','transition'],[1,0,1]):
            ax.plot([r['total_update'] for r in h],[r['details'][region]['rmse'][c] for r in h],label=name)
            ax.set(title=f'{region}: {"uv"[c]} validation RMSE',xlabel='total updates')
            ax.legend()
    fig.savefig(out/'validation_curves.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
    for name in nets:
        rows=list(csv.DictReader((root/'budget_12000'/name/'losses.csv').open()))
        ax.semilogy([int(r['total_update']) for r in rows],[float(r['total']) for r in rows],label=name)
    ax.set(xlabel='total updates (segment switch at 6000)',ylabel='total training loss');ax.legend()
    fig.savefig(out/'loss_curves.png',dpi=170);plt.close(fig)
    print('Validation diagnostics complete',root.name,flush=True)

def picture(pred,val,out):
    xy=val['xy'];t=val['actual_times'][0];truth=val['truth'][0]
    fig,axs=plt.subplots(2,3,figsize=(13,5),layout='constrained')
    for c in range(2):
        gain=abs(pred['uniform'][0,0,:,c]-truth[:,c])-abs(pred['gated'][0,0,:,c]-truth[:,c])
        limit=max(float(np.quantile(abs(gain),.98)),1e-6)
        for k,name in enumerate(['uniform','gated']):
            err=pred[name][0,0,:,c]-truth[:,c];lim=max(float(np.quantile(abs(pred[z][0,0,:,c]-truth[:,c]),.98)) for z in ['uniform','gated'])
            im=axs[c,k].scatter(*xy.T,c=err,s=3,cmap='RdBu_r',vmin=-lim,vmax=lim)
            axs[c,k].set_title(f'{name}: {"uv"[c]} signed error',fontsize=11);fig.colorbar(im,ax=axs[c,k],shrink=.75)
        im=axs[c,2].scatter(*xy.T,c=gain,s=3,cmap='RdBu',vmin=-limit,vmax=limit)
        axs[c,2].set_title(f'{"uv"[c]}: error reduction (blue = gain)',fontsize=11);fig.colorbar(im,ax=axs[c,2],shrink=.75)
        for ax in axs[c]:
            theta=np.linspace(0,2*np.pi,100);ax.plot(.5*np.cos(theta),.0625*np.sin(theta)+.25*np.sin(4*t),'k',lw=1)
            ax.axvline(.8,color='k',lw=.5,ls='--');ax.axvline(1.2,color='k',lw=.5,ls='--')
            ax.set(aspect='equal',xlabel='x/c',ylabel='y/c')
    fig.suptitle('First validation frame 129; view 0; display clipped at 98th percentile')
    fig.savefig(out/'gain_loss_map.png',dpi=170);plt.close(fig)

def final_score(root):
    # Selection must be fixed before opening the original 124 targets.
    lock=json.loads((HERE/'selection_lock.json').read_text());selection_hash=sha(HERE/'selection_lock.json')
    config=json.loads((root/'config.json').read_text())
    assert sha(PAYLOAD/'observations.npz')==config['observations_sha256']
    out=HERE/'final_comparison';out.mkdir(exist_ok=False)
    obs=dict(np.load(PAYLOAD/'observations.npz'));manifest=json.loads((PAYLOAD/'paper_manifest.json').read_text());edges=manifest['segment_edges']
    names=['uniform']+(['gated'] if lock['selected']=='gated' else [])
    for name in ['uniform','gated']:
        for j in [0,1]:assert sha(root/'budget_12000'/name/f'segment{j}.pt')==lock['primary_checkpoint_sha256'][f'{name}/segment{j}.pt']
    with np.load(ROOT/'PINN/runs/airfoil_local/prepared.npz') as z:xy=z['xy'];times=z['times'];fields=z['fields']
    import matplotlib.tri as mtri
    tri=mtri.Triangulation(*obs['xy'].T);index=tri.get_trifinder()(*xy.T);ids=np.flatnonzero(index>=0);xy=xy[ids]
    vertices=tri.triangles[index[ids]];p=obs['xy'][vertices];a=p[:,0]-p[:,2];b=p[:,1]-p[:,2];c=xy-p[:,2]
    det=a[:,0]*b[:,1]-a[:,1]*b[:,0];w0=(c[:,0]*b[:,1]-c[:,1]*b[:,0])/det;w1=(a[:,0]*c[:,1]-a[:,1]*c[:,0])/det
    w=np.stack([w0,w1,1-w0-w1],1);mapped=np.einsum('ni,tnic->tnc',w,obs['velocity'][:,vertices])
    nets={name:paper_load(root/'budget_12000'/name,new=True) for name in names}
    # Timing a rejected candidate's forward pass does not access target values.
    # Give both the same complete grid, query time, chunking and warm-cache rule.
    allnets=dict(nets)
    if 'gated' not in allnets:allnets['gated']=paper_load(root/'budget_12000/gated',new=True)
    full_timing={};benchmark_time=times[manifest['withheld_frames'][0]]
    for name,models in allnets.items():
        infer(models,xy,np.array([benchmark_time]),edges);elapsed=[]
        for _ in range(3):
            start=time.perf_counter();infer(models,xy,np.array([benchmark_time]),edges);elapsed.append(time.perf_counter()-start)
        full_timing[name]=dict(median_seconds=float(np.median(elapsed)),nodes=len(xy),chunk=8192,
            repetitions=3,warmups=1,threads=4,target_values_used=False)
    js(out/'full_inference_comparison.json',full_timing)
    sums={};energies={};counts={};rows=[];timings={name:[] for name in names}
    for slot,frame in enumerate(manifest['withheld_frames']):
        t=times[frame];hi=np.searchsorted(obs['times'],t);lo=hi-1;alpha=(t-obs['times'][lo])/(obs['times'][hi]-obs['times'][lo])
        pred={'interpolation':mapped[lo]*(1-alpha)+mapped[hi]*alpha}
        for name,models in nets.items():
            start=time.perf_counter();pred[name]=infer(models,xy,np.array([t]),edges)[0];timings[name].append(time.perf_counter()-start)
        true=fields[frame,ids,:2]
        for name,value in pred.items():
            err=(value.astype(float)-true)**2
            for region,mask in masks(xy,t).items():
                n=int(mask.sum());s=err[mask].sum(0);e=(true[mask].astype(float)**2).sum(0);key=(name,region)
                sums[key]=sums.get(key,np.zeros(2))+s;energies[key]=energies.get(key,np.zeros(2))+e;counts[key]=counts.get(key,0)+n
                rows.append(dict(method=name,frame=frame,region=region,u_rmse=float(np.sqrt(s[0]/n)),v_rmse=float(np.sqrt(s[1]/n))))
        if frame==manifest['figure_frame']:np.savez_compressed(out/'comparison_frame.npz',xy=xy,truth=true,time=t,frame=frame,**pred)
        if (slot+1)%20==0:print('Reserved comparison',slot+1,'/124',flush=True)
    summary=[]
    for (name,region),s in sums.items():
        e=energies[(name,region)];n=counts[(name,region)]
        summary.append(dict(method=name,region=region,count=n,u_rmse=float(np.sqrt(s[0]/n)),v_rmse=float(np.sqrt(s[1]/n)),u_l2_pct=float(100*np.sqrt(s[0]/e[0])),v_l2_pct=float(100*np.sqrt(s[1]/e[1]))))
    csvwrite(out/'regional_metrics.csv',summary);csvwrite(out/'frame_metrics.csv',rows)
    js(out/'inference.json',{k:dict(median_seconds=float(np.median(v)),nodes=len(xy),chunk=8192) for k,v in timings.items()})
    assert sha(HERE/'selection_lock.json')==selection_hash
    for name in ['uniform','gated']:
        for j in [0,1]:assert sha(root/'budget_12000'/name/f'segment{j}.pt')==lock['primary_checkpoint_sha256'][f'{name}/segment{j}.pt']
    js(out/'completion.json',dict(complete=True,selected=lock['selected'],nodes=len(xy),frames=124,selection_locked_before_scoring=True,
        test_used_for_selection=False,checkpoint_and_lock_hashes_unchanged=True,selection_sha256=selection_hash))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['validation','final']);p.add_argument('--seed',type=int,default=20261202);a=p.parse_args()
    torch.set_num_threads(4);root=HERE/f'seed_{a.seed}'
    development(root) if a.command=='validation' else final_score(root)
