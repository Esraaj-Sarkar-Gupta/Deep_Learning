"""Shared regional scoring; development decisions precede final test access."""
from pathlib import Path
import csv,importlib.util,json,sys,time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paper_model import MBPINN,predict
from regions import masks,upstream_gate
from train import js,csvwrite,sha
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];PAPER=HERE.parent/'mbpinn_paper_20261202'

def paper_load(directory,prefix='M2',new=False):
    paths=[directory/f'segment{j}.pt' for j in range(2)] if new else sorted(directory.glob(prefix+'_segment*.pt'))
    nets=[]
    for path in paths:
        ck=torch.load(path,map_location='cpu',weights_only=False);m=MBPINN(ck['bounds']);m.load_state_dict(ck['state']);nets.append(m.eval())
    return nets

@torch.no_grad()
def infer(nets,xy,times,edges):
    q=torch.tensor(np.column_stack([np.tile(xy,(len(times),1)),np.repeat(times,len(xy))]),dtype=torch.float32)
    return torch.cat([predict(nets,c,edges) for c in q.split(8192)]).numpy()[:,:2].reshape(len(times),len(xy),2)

def metrics(predictions,truth,xy,actual_times,out):
    # Predictions shape (views,frames,nodes,2); truth shape (frames,nodes,2).
    rows=[];perframe=[]
    for name,pred in predictions.items():
        aggregate={}
        for view in range(len(pred)):
            for k,t in enumerate(actual_times):
                err=(pred[view,k].astype(float)-truth[k])**2
                for region,mask in masks(xy,t).items():
                    n=int(mask.sum());s=err[mask].sum(0);e=(truth[k,mask].astype(float)**2).sum(0)
                    if n==0:continue
                    if region not in aggregate:aggregate[region]=[np.zeros(2),np.zeros(2),0]
                    a=aggregate[region];a[0]+=s;a[1]+=e;a[2]+=n
                    perframe.append(dict(method=name,view=view,frame_slot=k,actual_time=float(t),region=region,count=n,
                        u_rmse=float(np.sqrt(s[0]/n)),v_rmse=float(np.sqrt(s[1]/n)),u_l2_pct=float(100*np.sqrt(s[0]/e[0])),v_l2_pct=float(100*np.sqrt(s[1]/e[1]))))
        for region,(s,e,n) in aggregate.items():
            rows.append(dict(method=name,region=region,count=n,u_rmse=float(np.sqrt(s[0]/n)),v_rmse=float(np.sqrt(s[1]/n)),u_l2_pct=float(100*np.sqrt(s[0]/e[0])),v_l2_pct=float(100*np.sqrt(s[1]/e[1]))))
    csvwrite(out/'regional_metrics.csv',rows);csvwrite(out/'frame_metrics.csv',perframe)
    return rows,perframe

def interp(source_xy,source_uv,source_times,xy,queries):
    import matplotlib.tri as mtri
    tri=mtri.Triangulation(*source_xy.T);index=tri.get_trifinder()(*xy.T);assert (index>=0).all()
    vertices=tri.triangles[index];p=source_xy[vertices];a=p[:,0]-p[:,2];b=p[:,1]-p[:,2];c=xy-p[:,2]
    det=a[:,0]*b[:,1]-a[:,1]*b[:,0]
    w0=(c[:,0]*b[:,1]-c[:,1]*b[:,0])/det;w1=(a[:,0]*c[:,1]-a[:,1]*c[:,0])/det;w=np.stack([w0,w1,1-w0-w1],1)
    mapped=np.einsum('ni,tnic->tnc',w,source_uv[:,vertices])
    results=[]
    for view in queries:
        hi=np.searchsorted(source_times,view);lo=hi-1
        assert (lo>=0).all() and (hi<len(source_times)).all()
        alpha=((view-source_times[lo])/(source_times[hi]-source_times[lo]))[:,None,None]
        results.append(mapped[lo]*(1-alpha)+mapped[hi]*alpha)
    return np.array(results)

def baseline_map():
    out=HERE/'validation_reference_map';out.mkdir(exist_ok=False);torch.set_num_threads(4)
    val=dict(np.load(HERE/'payload/validation.npz'));obs=dict(np.load(HERE/'payload/observations.npz'))
    manifest=json.loads((HERE/'payload/paper_manifest.json').read_text());edges=manifest['segment_edges']
    xy=val['xy'];actual=val['actual_times'];query=val['query_times'];truth=val['truth'];ids=val['point_ids']
    predictions={'interpolation':interp(obs['xy'],obs['velocity'],obs['times'],xy,query)}
    for method in ['M0','M2']:
        nets=paper_load(PAPER/'pilot',method)
        predictions['paper_'+method+'_1200']=np.array([infer(nets,xy,q,edges) for q in query])
    # The old sparse PINN saw cycle-three sensor readings in fitting.
    spec=importlib.util.spec_from_file_location('legacy_pinn',ROOT/'PINN/train.py');legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
    ck=torch.load(ROOT/'PINN/results_airfoil_re300_19147/segmented/checkpoint.pt',map_location='cpu',weights_only=False)
    with np.load(ROOT/'PINN/runs/airfoil_local/prepared.npz') as z:times=z['times'];sensor_fields=z['fields'][val['frames']]
    old_edges=np.linspace(times[0],times[-1],5);model=legacy.Net(ck['config']['width']).eval();pred=[]
    with torch.no_grad():
        for t in actual:
            segment=legacy.route_segment(old_edges,t);model.load_state_dict(ck['completed'][segment])
            q=torch.tensor(np.column_stack([xy,np.full(len(xy),t)]),dtype=torch.float32);pred.append(model(q).numpy()[:,:2])
    predictions['legacy_segmented_40k_reference']=np.broadcast_to(np.array(pred)[None],(2,len(actual),len(xy),2))
    # The rank-16 decoder had dense historical fitting and cycle-three selection.
    ck=torch.load(ROOT/'PINN/runs/airfoil_local/later_cycle/frozen_encoder.pt',map_location='cpu',weights_only=False)
    sensors=ck['sensors'].numpy();rank=ck['rank'];encoder=torch.nn.Sequential(torch.nn.Linear(128,64),torch.nn.Tanh(),torch.nn.Linear(64,rank));encoder.load_state_dict(ck['encoder']);encoder.eval()
    with torch.no_grad():
        readings=torch.tensor(sensor_fields[:,sensors].reshape(len(actual),-1))
        coef=encoder((readings-ck['observation_mean'])/ck['observation_scale'])*ck['coefficient_scale']
        modes=ck['modes'].reshape(rank,-1,2)[:,ids].reshape(rank,-1);mean=ck['field_mean'].reshape(-1,2)[ids].flatten()
        pred=(coef@modes+mean).reshape(len(actual),len(xy),2).numpy()
    predictions['dense_encoder_reference']=np.broadcast_to(pred[None],(2,*pred.shape))
    rows,frames=metrics(predictions,truth,xy,actual,out)
    js(out/'information_access.json',dict(paper_M0_M2_interpolation='matched five coarsened bulk snapshots; query time phase-folded from actual cycle three',
        legacy_segmented='64 sensors at all saved times, including cycle three; descriptive reference, not unseen-time validation',
        dense_encoder='dense cycles 1–2, dense cycle-three selection, 64 clean current sensors; privileged reference; no causal architecture inference',
        selection='only the new matched pair and interpolation are eligible for variant/blend selection'))
    # Matched task winner maps, with references in the table instead of hiding
    # their extra information by mixing them into the matched winner labels.
    methods=['interpolation','paper_M0_1200','paper_M2_1200']
    error=np.stack([((predictions[m]-truth[None])**2).mean((0,1)) for m in methods])
    winner=error.argmin(0)
    np.savez_compressed(out/'point_winners.npz',xy=xy,winner_uv=winner,methods=methods,mean_squared_error=error)
    fig,axs=plt.subplots(2,1,figsize=(11,6),layout='constrained')
    from matplotlib.colors import ListedColormap
    for j,ax in enumerate(axs):
        im=ax.scatter(*xy.T,c=winner[:,j],s=3,cmap=ListedColormap(['#444444','#cb5c24','#2476b9']),vmin=-.5,vmax=2.5)
        ax.set(aspect='equal',title=f'{"uv"[j]}: lowest validation MSE at each sampled node',xlabel='x/c',ylabel='y/c')
        cb=fig.colorbar(im,ax=ax,ticks=[0,1,2]);cb.ax.set_yticklabels(methods)
    fig.savefig(out/'winner_map.png',dpi=170);plt.close(fig)
    print('Validation reference map complete')

if __name__=='__main__':baseline_map()
