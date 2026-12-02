"""Matched-data comparison of global rank 22 with frozen rank 16 + local rank 6."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'reference'))
import airfoil_later_cycle as later
import airfoil_residual_specialist as local


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()


def json_out(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')


def csv_out(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


class Global(nn.Module):
    def __init__(self,state,ids,nodes):
        super().__init__()
        self.decoder=local.FrozenEncoder(state,ids,nodes)

    def forward(self,sensors,times):
        return self.decoder(self.decoder.observations(sensors))


class Composite(nn.Module):
    def __init__(self,base_state,extra,ids,xy):
        super().__init__()
        base=local.FrozenEncoder(base_state,ids,len(xy))
        c=extra['selection']
        self.model=local.GatedResidual(base,c['region'],c['width'],
            extra['support'].numpy(),xy[ids],extra['modes'],extra['scale'])
        self.model.head.load_state_dict(extra['head'])
        self.requires_grad_(False).eval()

    def forward(self,sensors,times):
        return self.model(self.model.base.observations(sensors),times)


def counts(state,extra=None):
    mlp=sum(v.numel() for v in state['encoder'].values())
    spatial=state['modes'].numel()+state['field_mean'].numel()
    parameters=mlp
    if extra is not None:
        parameters+=sum(v.numel() for v in extra['head'].values())
        spatial+=extra['modes'].numel()
    return dict(encoder_parameters=parameters,decoder_coefficients=spatial,
                total_encoder_and_decoder_scalars=parameters+spatial,
                float32_encoder_decoder_bytes=4*(parameters+spatial))


@torch.inference_mode()
def predict(model,obs,times,batch=8):
    return torch.cat([model(obs[i:i+batch],times[i:i+batch])
                      for i in range(0,len(obs),batch)]).numpy()


@torch.inference_mode()
def evaluate(models,data,ids,test,sensors,extra,out):
    obs=torch.from_numpy(data['fields'][np.ix_(test,sensors)])
    times=data['times'][test]; xy=data['xy'][ids]
    region=extra['selection']['region']; width=extra['selection']['width']
    totals={}; probes=[]
    probe_ids={name:int(np.linalg.norm(xy-point,axis=1).argmin()) for name,point in local.PROBES.items()}
    outside_delta=0.
    for start in range(0,len(test),8):
        ix=test[start:start+8]; tt=times[start:start+8]
        predictions={k:model(obs[start:start+8],tt).numpy() for k,model in models.items()}
        for i,frame in enumerate(ix):
            truth=data['fields'][frame,ids].astype(float)
            x=xy[:,0]; y=xy[:,1]
            margin=local.gate_margin(region,xy,np.array([tt[i]]))[0]
            masks={'full_field':np.ones(len(ids),bool),
                   'trailing_edge':(x>=.25)&(x<.8)&(abs(y-.25*np.sin(4*tt[i]))<=.30),
                   'blend_zone':(abs(margin)<width),
                   'near_wake':(x>=.8)&(x<2.5)&(abs(y)<=.6),
                   'downstream':(x>=2.5)&(x<=6)&(abs(y)<=.75)}
            outside=margin<=-width
            outside_delta=max(outside_delta,float(np.max(abs(
                predictions['local16_plus6'][i,outside]-predictions['global16'][i,outside]))))
            for method,pred in predictions.items():
                err=(pred[i].astype(float)-truth)**2
                for region_name,mask in masks.items():
                    key=(method,region_name)
                    if key not in totals: totals[key]=[np.zeros(2),np.zeros(2),0]
                    totals[key][0]+=err[mask].sum(0)
                    totals[key][1]+=(truth[mask]**2).sum(0)
                    totals[key][2]+=int(mask.sum())
                for name,j in probe_ids.items():
                    probes.append(dict(method=method,probe=name,time=float(tt[i]),node_id=int(ids[j]),
                        u=float(pred[i,j,0]),v=float(pred[i,j,1]),truth_u=float(truth[j,0]),truth_v=float(truth[j,1])))
        print('Scored',min(start+8,len(test)),'of',len(test),'test frames',flush=True)
    rows=[]
    for (method,region_name),(sse,energy,n) in totals.items():
        for j,c in enumerate('uv'):
            rows.append(dict(method=method,region=region_name,component=c,samples=n,
                rmse=float(np.sqrt(sse[j]/n)),relative_l2_pct=float(100*np.sqrt(sse[j]/energy[j]))))
    csv_out(out/'accuracy.csv',rows); csv_out(out/'probes.csv',probes)
    assert outside_delta==0.,outside_delta
    json_out(out/'outside_identity.json',dict(max_delta=outside_delta))
    for c,target in [('u',1.0047195337926202),('v',2.0106491982473997)]:
        actual=next(r['relative_l2_pct'] for r in rows if r['method']=='global16' and r['region']=='full_field' and r['component']==c)
        assert abs(actual-target)<1e-4
    return obs,times


@torch.inference_mode()
def benchmark(models,obs,times,out):
    # Identical inputs and decoding targets; alternate order to reduce order bias.
    result=[]; raw=[]; names=list(models)
    for mode,n,batch,repeats in [('single_frame',1,1,21),('cycle_batch8',len(obs),8,9)]:
        runs={name:[] for name in names}
        for i in range(repeats+2):
            order=names if i%2==0 else names[::-1]
            for name in order:
                begin=perf_counter()
                prediction=predict(models[name],obs[:n],times[:n],batch)
                seconds=perf_counter()-begin
                assert prediction.shape==(n,300020,2)
                del prediction
                if i>=2:
                    ms=seconds*1000/n; runs[name].append(ms)
                    raw.append(dict(mode=mode,repeat=i-2,method=name,ms_per_frame=ms))
        for name,values in runs.items():
            result.append(dict(method=name,mode=mode,batch_size=batch,frames=n,repeats=repeats,
                median_ms_per_frame=float(np.median(values)),p25_ms=float(np.percentile(values,25)),
                p75_ms=float(np.percentile(values,75))))
        print('Timed',mode,flush=True)
    csv_out(out/'inference.csv',result); csv_out(out/'inference_repeats.csv',raw)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--project',type=Path,default=HERE.parents[2])
    p.add_argument('--out',type=Path,default=HERE/'results')
    a=p.parse_args(); out=a.out; out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    source=a.project/'PINN/runs/airfoil_local'
    base_path=source/'later_cycle/frozen_encoder.pt'
    extra_path=source/'residual_specialist/frozen_specialist.pt'
    data_path=source/'prepared.npz'
    hashes={key:sha(path) for key,path in [('base',base_path),('local6',extra_path),('data',data_path)]}
    with np.load(data_path,allow_pickle=False) as z: data={k:z[k] for k in z.files}
    state=torch.load(base_path,map_location='cpu',weights_only=False)
    extra=torch.load(extra_path,map_location='cpu',weights_only=False)
    assert hashes['base']==extra['selection']['base_sha256']
    assert hashes['data']==extra['selection']['data_sha256']
    assert state['rank']==16 and len(extra['modes'])==6
    sensors=state['sensors'].numpy()
    groups,edges=later.cycle_split(data['times'])
    protocol=json.loads((source/'later_cycle/protocol.json').read_text())
    for name,ix in groups.items(): assert ix.tolist()==protocol['groups'][name]['indices']
    ids=np.flatnonzero(~np.isin(np.arange(len(data['xy'])),sensors))
    print('Fitting rank 22, seed 42, 600 epochs; train',len(groups['train']),'dev',len(groups['validation']),flush=True)
    train_fields=torch.from_numpy(data['fields'][groups['train']])
    dev_fields=torch.from_numpy(data['fields'][groups['validation']])
    later.RANK=22
    start=perf_counter()
    _,new=later.fit(train_fields,dev_fields,sensors)
    training_seconds=perf_counter()-start
    del train_fields,dev_fields
    new.update(sensors=state['sensors'],seed=42,rank=22)
    torch.save(new,out/'global22.pt')
    # Standalone deployable composite includes base, local modes, support geometry.
    xy=data['xy']; support_xy=torch.from_numpy(xy[ids[extra['support'].numpy()]])
    torch.save(dict(base=state,local=extra,support_xy=support_xy),out/'local16_plus6.pt')
    lock={path.name:sha(path) for path in [out/'global22.pt',out/'local16_plus6.pt']}
    metadata=dict(input_sha256=hashes,checkpoint_before_test_sha256=lock,
        cycles={k:v.tolist() for k,v in groups.items()},edges=edges.tolist(),seed=42,
        global22_epochs=600,global22_selected_epoch=new['selected_epoch'],global22_training_seconds=training_seconds,
        local_selection=extra['selection'],normalization='training-cycle sensor means/scales, POD coefficient scale; physical velocities',
        holdout='Dense cycles 1-2 for fit; cycle 3 for selection; cycle 4 for final scoring; same-frame 64 sensors at inference',
        caveat='single-seed implementation comparison; global width64 jointly trained, local frozen width64 base plus width16 residual head selected in earlier 360-step/two-gate search',
        inference='CPU, 4 torch threads, resident weights, full 300020 nonsensor node uv output; include sensor normalization, MLP, decoding, local gate/scatter, output concatenation; exclude data loading and metrics',
        environment=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,processor=platform.processor()))
    json_out(out/'protocol.json',metadata)
    print('Global checkpoint frozen at epoch',new['selected_epoch'],'fit seconds',training_seconds,flush=True)
    models={'global16':Global(state,ids,len(xy)),
            'global22':Global(new,ids,len(xy)),
            'local16_plus6':Composite(state,extra,ids,xy)}
    for model in models.values(): model.eval().requires_grad_(False)
    cost=[]
    for name,s,e,path in [('global16',state,None,base_path),('global22',new,None,out/'global22.pt'),
                         ('local16_plus6',state,extra,out/'local16_plus6.pt')]:
        cost.append(dict(method=name,**counts(s,e),checkpoint_bytes=path.stat().st_size))
    csv_out(out/'model_cost.csv',cost)
    obs,times=evaluate(models,data,ids,groups['test'],sensors,extra,out)
    benchmark(models,obs,times,out)
    for name,value in lock.items(): assert sha(out/name)==value
    assert sha(base_path)==hashes['base'] and sha(extra_path)==hashes['local6']
    print('Accuracy, cost, and inference comparison completed',flush=True)


if __name__=='__main__': main()
