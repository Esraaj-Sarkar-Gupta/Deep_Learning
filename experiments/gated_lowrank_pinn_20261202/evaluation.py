"""Shared regional scoring; development decisions precede final test access."""
from pathlib import Path
import csv,importlib.util,json,sys,time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paper_model import MBPINN,predict
from regions import masks
from model import build
from train import js,csvwrite,sha
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];PAPER=HERE.parent/'mbpinn_paper_20261202'

def paper_load(directory,prefix='M2',new=False):
    paths=[directory/f'segment{j}.pt' for j in range(2)] if new else sorted(directory.glob(prefix+'_segment*.pt'))
    nets=[]
    for path in paths:
        ck=torch.load(path,map_location='cpu',weights_only=False);m=build(ck.get('variant','uniform'),ck['bounds']);m.load_state_dict(ck['state']);nets.append(m.eval())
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
