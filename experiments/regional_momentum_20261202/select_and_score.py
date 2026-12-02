"""Lock validation decisions before reading the reserved 124 field frames."""
from pathlib import Path
import argparse,csv,json,time
import numpy as np
import torch
from evaluation import HERE,ROOT,PAPER,paper_load,infer,interp,metrics
from regions import upstream_gate,masks
from train import js,sha,csvwrite
from paper_model import residual,fluid,surface,routes
OUTPUT=HERE

def constraint_checks(models,manifest,val,out):
    rng=np.random.default_rng(9307);edge=manifest['segment_edges']
    q=torch.tensor(np.column_stack([rng.uniform(-1.5,6,8192),rng.uniform(-1.5,1.5,8192),rng.uniform(edge[0],edge[-1],8192)]),dtype=torch.float32)
    q=q[fluid(q,.01)];branch=routes(q[:,2],edge);result={}
    for name,nets in models.items():
        r=torch.empty((len(q),3))
        for j,net in enumerate(nets):
            keep=branch==j;parts=[]
            for c in q[keep].split(128):parts.append(residual(net,c.clone()).detach())
            r[keep]=torch.cat(parts)
        byregion={}
        # Per-point geometry-dependent masks at their own random times.
        xx=q[:,0].numpy();yy=q[:,1].numpy();tt=q[:,2].numpy()
        rm=dict(full=np.ones(len(q),bool),upstream=xx<-.8,near_body=(abs(xx)<.8)&(abs(yy-.25*np.sin(4*tt))<.4),wake=(xx>=.8)&(abs(yy)<=.6))
        for region,keep in rm.items():byregion[region]=r[keep].square().mean(0).sqrt().tolist()
        walls=[]
        with torch.no_grad():
            for j,net in enumerate(nets):
                t=torch.tensor(np.repeat(val['query_times'][j],64),dtype=torch.float32);theta=torch.tensor(np.tile(np.arange(64)*2*np.pi/64,len(val['actual_times'])),dtype=torch.float32)
                wq,wy=surface(t,theta);walls.append(net(wq)[:,:2]-wy)
            wall=torch.cat(walls).square().mean(0).sqrt().tolist()
            iq=torch.tensor(np.column_stack([val['xy'],np.full(len(val['xy']),edge[1])]),dtype=torch.float32)
            jump=(nets[1](iq)-nets[0](iq)).square().mean(0).sqrt().tolist()
        result[name]=dict(residual_rms_c_mx_my_by_region=byregion,analytic_wall_rmse_uv=wall,interface_jump_rms_uvp=jump)
    js(out/'constraint_diagnostics.json',dict(point_seed=9307,fluid_queries=len(q),models=result,pressure_reference=False))

def development(run):
    torch.set_num_threads(4)
    selected=json.loads((run/'selection.json').read_text());budget=selected['budget'];variant=selected['selected']
    out=OUTPUT/'selected_validation';out.mkdir(exist_ok=False)
    val=dict(np.load(HERE/'payload/validation.npz'));obs=dict(np.load(HERE/'payload/observations.npz'));manifest=json.loads((HERE/'payload/paper_manifest.json').read_text())
    xy=val['xy'];query=val['query_times'];edges=manifest['segment_edges'];pred={}
    pred['interpolation']=interp(obs['xy'],obs['velocity'],obs['times'],xy,query)
    model_sets={}
    for name in ['uniform','wake_weighted']:
        nets=paper_load(run/f'budget_{budget}'/name,new=True)
        model_sets[name]=nets
        pred[name]=np.array([infer(nets,xy,q,edges) for q in query])
    constraint_checks(model_sets,manifest,val,out)
    rows,frame=metrics(pred,val['truth'],xy,val['actual_times'],out)
    records={(r['method'],r['view'],r['frame_slot'],r['region']):r for r in frame}
    wins={}
    for c in ['u','v']:
        cases=[(v,k) for v in range(2) for k in range(len(val['actual_times']))]
        wins[c]=float(np.mean([records[('interpolation',v,k,'upstream')][c+'_rmse']<records[(variant,v,k,'upstream')][c+'_rmse'] for v,k in cases]))
    aggregate={r['method']:r for r in rows if r['region']=='upstream'}
    trigger=all(wins[c]>=.8 and aggregate['interpolation'][c+'_rmse']<aggregate[variant][c+'_rmse'] for c in ['u','v'])
    use_blend=False
    alpha=upstream_gate(xy)
    # Always score the predeclared blend on validation when the trigger holds.
    if trigger:
        blend=alpha[None,None,:,None]*pred['interpolation']+(1-alpha[None,None,:,None])*pred[variant]
        assert np.array_equal(blend[:,:,alpha==0],pred[variant][:,:,alpha==0])
        pred['selected_upstream_blend']=blend
        rows,frame=metrics(pred,val['truth'],xy,val['actual_times'],out)
        grouped={(r['method'],r['region']):r for r in rows}
        use_blend=all(grouped[('selected_upstream_blend','upstream')][c+'_rmse']<grouped[(variant,'upstream')][c+'_rmse'] for c in ['u','v']) and grouped[('selected_upstream_blend','full')]['v_rmse']<=grouped[(variant,'full')]['v_rmse']
    # Lock every candidate and the final choice before opening any final truth.
    lock=dict(budget=budget,selected_variant=variant,upstream_blend_trigger=trigger,upstream_blend_enabled=use_blend,upstream_interpolation_win_fraction=wins,
              checkpoints={f'{name}/segment{j}.pt':sha(run/f'budget_{budget}'/name/f'segment{j}.pt') for name in ['uniform','wake_weighted'] for j in [0,1]},
              selection_source='63 cycle-three actual frames, two phase-folded views, 8192 fixed nodes; no reserved 124-frame access',
              checkpoint_selection='final states at selected fixed budget',test_previously_seen='these 124 frames were scored in the earlier project pilot; reserved for this ablation, not an untouched external test')
    js(OUTPUT/'selection_lock.json',lock)
    np.savez_compressed(out/'predictions.npz',**pred,truth=val['truth'],xy=xy,actual_times=val['actual_times'])
    print('Frozen variant/blend:',lock)
    return lock

def final_score(run):
    lock=json.loads((OUTPUT/'selection_lock.json').read_text());budget=lock['budget'];variant=lock['selected_variant'];torch.set_num_threads(4)
    selection_hash=sha(OUTPUT/'selection_lock.json')
    out=OUTPUT/'final_comparison';out.mkdir(exist_ok=False)
    obs=dict(np.load(HERE/'payload/observations.npz'));manifest=json.loads((HERE/'payload/paper_manifest.json').read_text());edges=manifest['segment_edges']
    for name in ['uniform','wake_weighted']:
        for j in [0,1]:assert sha(run/f'budget_{budget}'/name/f'segment{j}.pt')==lock['checkpoints'][f'{name}/segment{j}.pt']
    with np.load(ROOT/'PINN/runs/airfoil_local/prepared.npz') as z:xy=z['xy'];times=z['times']
    # Same common scoring hull as the paper pilot, selected by coordinates only.
    import matplotlib.tri as mtri
    tri=mtri.Triangulation(*obs['xy'].T);common=tri.get_trifinder()(*xy.T)>=0
    ids=np.flatnonzero(common);xy=xy[ids];frames=np.array(manifest['withheld_frames']);ts=times[frames]
    alpha=upstream_gate(xy)
    js(out/'coverage.json',dict(nodes=len(xy),full_prepared_nodes=len(common),blend_support_nodes=int((alpha>0).sum()),blend_support_fraction=float((alpha>0).mean()),
        fully_interpolation_nodes=int((alpha==1).sum()),fully_interpolation_fraction=float((alpha==1).mean()),mean_interpolation_coefficient=float(alpha.mean()),active_blend_support_fraction=float((alpha>0).mean()) if lock['upstream_blend_enabled'] else 0.,
        gate='quintic in x: alpha=1 at x<=-1.2, alpha=0 at x>=-.8; independent of CFD values',wake_and_near_body_unchanged=True))
    # This is the first new-task access to reserved intermediate target fields.
    with np.load(ROOT/'PINN/runs/airfoil_local/prepared.npz') as z:fields=z['fields']
    nets={name:paper_load(run/f'budget_{budget}'/name,new=True) for name in ['uniform','wake_weighted']}
    # Interpolation only needs the same five sparse-in-time observed arrays.
    all_rows=[];all_frames=[];sums={};energy={};counts={};picture={}
    timings={name:[] for name in nets}
    # Map spatially once, then perform temporal interpolation per frame.
    # Spatial helper at exact endpoint times is built directly, avoiding extrapolation.
    index=tri.get_trifinder()(*xy.T);vertices=tri.triangles[index];p=obs['xy'][vertices];a=p[:,0]-p[:,2];b=p[:,1]-p[:,2];c=xy-p[:,2]
    det=a[:,0]*b[:,1]-a[:,1]*b[:,0];w0=(c[:,0]*b[:,1]-c[:,1]*b[:,0])/det;w1=(a[:,0]*c[:,1]-a[:,1]*c[:,0])/det;w=np.stack([w0,w1,1-w0-w1],1)
    mapped=np.einsum('ni,tnic->tnc',w,obs['velocity'][:,vertices])
    for slot,frame in enumerate(frames):
        t=times[frame];hi=np.searchsorted(obs['times'],t);lo=hi-1;fraction=(t-obs['times'][lo])/(obs['times'][hi]-obs['times'][lo])
        pred={'interpolation':mapped[lo]*(1-fraction)+mapped[hi]*fraction}
        for name in nets:
            start=time.perf_counter();pred[name]=infer(nets[name],xy,np.array([t]),edges)[0];timings[name].append(time.perf_counter()-start)
        if lock['upstream_blend_enabled']:
            pred['selected_upstream_blend']=alpha[:,None]*pred['interpolation']+(1-alpha[:,None])*pred[variant]
            assert np.array_equal(pred['selected_upstream_blend'][alpha==0],pred[variant][alpha==0])
        true=fields[frame,ids,:2]
        for name,value in pred.items():
            err=(value.astype(float)-true)**2
            for region,mask in masks(xy,t).items():
                n=int(mask.sum());s=err[mask].sum(0);e=(true[mask].astype(float)**2).sum(0);key=(name,region)
                sums[key]=sums.get(key,np.zeros(2))+s;energy[key]=energy.get(key,np.zeros(2))+e;counts[key]=counts.get(key,0)+n
                all_frames.append(dict(method=name,frame=int(frame),time=float(t),region=region,u_rmse=float(np.sqrt(s[0]/n)),v_rmse=float(np.sqrt(s[1]/n)),u_l2_pct=float(100*np.sqrt(s[0]/e[0])),v_l2_pct=float(100*np.sqrt(s[1]/e[1]))))
        if frame==manifest['figure_frame']:picture=dict(xy=xy,truth=true,frame=frame,time=t,**pred)
        if (slot+1)%20==0:print('Final comparison',slot+1,'/124',flush=True)
    for (name,region),s in sums.items():
        e=energy[(name,region)];n=counts[(name,region)];all_rows.append(dict(method=name,region=region,count=n,u_rmse=float(np.sqrt(s[0]/n)),v_rmse=float(np.sqrt(s[1]/n)),u_l2_pct=float(100*np.sqrt(s[0]/e[0])),v_l2_pct=float(100*np.sqrt(s[1]/e[1]))))
    csvwrite(out/'regional_metrics.csv',all_rows);csvwrite(out/'frame_metrics.csv',all_frames)
    np.savez_compressed(out/'comparison_frame.npz',**picture)
    js(out/'inference.json',{k:dict(median_seconds=float(np.median(v)),nodes=len(xy),chunk=8192) for k,v in timings.items()})
    for name in ['uniform','wake_weighted']:
        for j in [0,1]:assert sha(run/f'budget_{budget}'/name/f'segment{j}.pt')==lock['checkpoints'][f'{name}/segment{j}.pt']
    assert sha(OUTPUT/'selection_lock.json')==selection_hash
    js(out/'completion.json',dict(complete=True,selection_locked_before_test=True,selection_sha256=selection_hash,test_used_for_selection=False,checkpoints_and_selection_unchanged=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['select','final']);p.add_argument('--run',type=Path,default=HERE/'runs');p.add_argument('--output-root',type=Path,default=HERE);a=p.parse_args()
    OUTPUT=a.output_root;OUTPUT.mkdir(parents=True,exist_ok=True)
    development(a.run) if a.command=='select' else final_score(a.run)
