"""Reproduce the handed-off encoder, fit sensor-only correction, lock then test."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from core import Gate, Correction, corrected, PERIOD, REGIONS, smoke

torch.set_num_threads(4)
SEED = 20261202
PROBES = {'trailing_edge': (.57, 0), 'near_wake': (1.5, 0), 'downstream': (4., 0)}


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Encoder(nn.Module):
    def __init__(self, state, nodes):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128,64), nn.Tanh(), nn.Linear(64,state['rank']))
        self.net.load_state_dict(state['encoder'])
        for key in ('observation_mean', 'observation_scale', 'coefficient_scale'):
            self.register_buffer(key, state[key])
        self.register_buffer('modes', state['modes'].reshape(state['rank'],nodes,2))
        self.register_buffer('field_mean', state['field_mean'].reshape(nodes,2))
        self.requires_grad_(False).eval()

    def coefficients(self, sensor_velocity):
        obs = sensor_velocity.flatten(1)
        return self.net((obs-self.observation_mean)/self.observation_scale)*self.coefficient_scale

    def decode(self, coefficient, ids):
        return (coefficient @ self.modes[:,ids].flatten(1)).reshape(-1,len(ids),2)+self.field_mean[ids]


def split_cycles(times):
    edges = times[0]+np.arange(5)*PERIOD
    groups = [np.flatnonzero((times >= a)&(times < b)) for a,b in zip(edges[:-1],edges[1:])]
    assert [len(x) for x in groups] == [64,64,64,64]
    return groups, edges


def frame_masks(xy, t, gate):
    core, blend = gate.regions(xy, t)
    return {'trailing_edge': ((xy[:,0]>=.25)&(xy[:,0]<=.8)&
            ((xy[:,1]-.25*torch.sin(4*t)).abs()<=.3)),
            'specialist_region': core, 'blend_zone': blend,
            'near_wake': (xy[:,0]>=.8)&(xy[:,0]<2.5)&(xy[:,1].abs()<=.6),
            'downstream': (xy[:,0]>=2.5)&(xy[:,0]<=6)&(xy[:,1].abs()<=.75),
            'full_field': torch.ones(len(xy), dtype=torch.bool)}


@torch.no_grad()
def select_region(base, coeff, fields, xy, times, dev, held, out):
    totals={key:0. for key in REGIONS}
    counts={key:0 for key in REGIONS}
    for i in dev:
        prediction=base.decode(coeff[i:i+1],held)[0]
        target=torch.from_numpy(fields[i,held])
        error=(prediction-target).double().square().sum(-1)
        for region,(left,right,height) in REGIONS.items():
            y=xy[held,1]-(.25*np.sin(4*times[i]) if region=='trailing_edge' else 0)
            mask=(xy[held,0]>=left)&(xy[held,0]<right)&(y.abs()<=height)
            totals[region]+=float(error[mask].sum())
            counts[region]+=int(mask.sum())
    selected=max(totals,key=totals.get)
    write_json(out/'region_selection.json', dict(source='cycle_three_only',
        rule='largest summed u+v squared error among three predeclared neighborhoods',
        selected=selected, sse=totals, counts=counts, regions=REGIONS))
    return selected


def coverage(gate, sensor_xy, sensor_ids, out):
    phase=torch.arange(4096,dtype=torch.float64)*2*np.pi/4096
    points=sensor_xy.double()[None].expand(len(phase),-1,-1)
    weights=gate(points,phase[:,None].expand(-1,len(sensor_xy)))
    active=weights>0
    rows=[]
    for j in torch.where(active.any(0))[0].tolist():
        ix=torch.where(active[:,j])[0]
        # Sampled phase rows preserve disconnected intervals without ambiguity.
        rows.extend(dict(sensor_id=int(sensor_ids[j]), phase_rad=float(phase[i]),
                         weight=float(weights[i,j])) for i in ix.tolist())
    if rows: write_csv(out/'sensor_phase_coverage.csv',rows)
    bins=[]
    for b in range(16):
        chunk=active[b*256:(b+1)*256]
        bins.append(dict(start_phase_rad=b*2*np.pi/16,
                         end_phase_rad=(b+1)*2*np.pi/16,
                         distinct_sensors=int(chunk.any(0).sum()),
                         uncovered_fraction=float((~chunk.any(1)).double().mean())))
    result=dict(phase_samples=4096, distinct_sensor_ids=sensor_ids[active.any(0)].tolist(),
                sensor_xy=sensor_xy[active.any(0)].tolist(),
                no_coverage_fraction=float((~active.any(1)).double().mean()), bins=bins,
                gate_weight_min_max=[float(weights.max(1).values.min()),float(weights.max())],
                physics_loss=False, limitation='Only one spatial observation location; spatial correction is not identifiable from sensors alone.')
    write_json(out/'coverage.json',result)
    return result


@torch.no_grad()
def dev_loss(model, xy, times, truth, prediction):
    total=0.
    for i in range(len(times)):
        t=times[i].expand(len(xy))
        pred=corrected(prediction[i],model,xy,t)
        total+=float((pred-truth[i]).double().square().sum())
    return total/(truth.numel())


def fit(base, coeff, data, sensors, train, dev, gate, out, steps):
    xy=torch.from_numpy(data['xy'])
    times=torch.from_numpy(data['times']).float()
    # Fixed dev sampling is frozen before training; no test values enter selection.
    rng=np.random.default_rng(SEED)
    held=np.flatnonzero(~np.isin(np.arange(len(xy)),sensors))
    active=gate(xy[held][None], times[dev,None]).max(0).values>0
    candidates=held[active.numpy()]
    chosen=np.sort(rng.choice(candidates,min(1024,len(candidates)),replace=False))
    write_json(out/'selection_nodes.json',dict(seed=SEED,node_ids=chosen.tolist(),
               rule='uniform sample of cycle-three union gate support, fixed before pilot'))
    with torch.no_grad():
        dev_base=base.decode(coeff[dev],chosen)
        train_base=base.decode(coeff[train],sensors)
    dev_truth=torch.from_numpy(data['fields'][np.ix_(dev,chosen)])
    # ONLY the existing 64 sensor velocities are read as fitting targets.
    sensor_targets=torch.from_numpy(data['fields'][np.ix_(train,sensors)])
    sensor_xy=xy[sensors][None].expand(len(train),-1,-1)
    sensor_t=times[train,None].expand(-1,len(sensors))
    torch.manual_seed(SEED)
    model=Correction(gate)
    assert torch.equal(corrected(dev_base[0],model,xy[chosen],times[dev[0]].expand(len(chosen))),dev_base[0])
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    best=dev_loss(model,xy[chosen],times[dev],dev_truth,dev_base)
    initial=best
    state=copy.deepcopy(model.state_dict()); best_step=0; history=[]
    scale=base.observation_scale.reshape(64,2)
    start=time.perf_counter()
    for step in range(1,steps+1):
        optimizer.zero_grad()
        predicted=corrected(train_base,model,sensor_xy,sensor_t)
        loss=((predicted-sensor_targets)/scale).square().mean()
        loss.backward(); optimizer.step()
        if step%50==0 or step==steps:
            score=dev_loss(model,xy[chosen],times[dev],dev_truth,dev_base)
            history.append(dict(step=step,sensor_normalized_mse=float(loss.detach()),cycle3_mse=score))
            if score<best:
                best=score; best_step=step; state=copy.deepcopy(model.state_dict())
            print('pilot',step,'dev',score,'best_step',best_step,flush=True)
    elapsed=time.perf_counter()-start
    model.load_state_dict(state)
    metadata=dict(seed=SEED,steps=steps,selected_step=best_step,runtime_seconds=elapsed,
                  initial_dev_mse=initial,selected_dev_mse=best,gate=gate.__dict__,
                  loss='64-sensor componentwise observation-scale-normalized velocity MSE',
                  selection='minimum cycle-three union-support sampled physical uv MSE; step zero eligible; every 50 steps',
                  fit_frames=train.tolist(),dev_frames=dev.tolist(),physics_loss=False,
                  dense_fit_targets=False,device='cpu',threads=4,
                  parameter_count=sum(p.numel() for p in model.parameters()))
    torch.save(dict(correction=state,metadata=metadata),out/'specialist.pt')
    write_json(out/'pilot.json',metadata); write_csv(out/'training.csv',history)
    return model


@torch.no_grad()
def evaluate(base,coeff,data,held,frames,gate,model,out,prefix,blend_sensors=None):
    xy=torch.from_numpy(data['xy'][held])
    totals={}; probe_rows=[]
    probe_ids={name:int(np.linalg.norm(data['xy'][held]-point,axis=1).argmin())
               for name,point in PROBES.items()}
    outside_max=0.
    if blend_sensors is not None:
        import matplotlib.tri as mtri
        points=data['xy'][blend_sensors]; target=data['xy'][held]
        tri=mtri.Triangulation(*points.T)
        tid=tri.get_trifinder()(*target.T); inside=tid>=0
        vertices=np.empty((len(held),3),dtype=int); weights=np.zeros((len(held),3))
        vertices[inside]=tri.triangles[tid[inside]]
        p=points[vertices[inside]].astype(float)
        a,b=p[:,0]-p[:,2],p[:,1]-p[:,2]; c=target[inside]-p[:,2]
        det=a[:,0]*b[:,1]-a[:,1]*b[:,0]
        weights[inside,0]=(c[:,0]*b[:,1]-c[:,1]*b[:,0])/det
        weights[inside,1]=(a[:,0]*c[:,1]-a[:,1]*c[:,0])/det
        weights[inside,2]=1-weights[inside,:2].sum(1)
        for start in range(0,len(held),4096):
            rows=np.flatnonzero(~inside[start:start+4096])+start
            nearest=((target[rows,None]-points)**2).sum(-1).argmin(-1)
            vertices[rows]=nearest[:,None]; weights[rows,0]=1
    for frame in frames:
        t=torch.tensor(float(data['times'][frame]),dtype=torch.float32)
        ref=base.decode(coeff[frame:frame+1],held)[0]
        truth=torch.from_numpy(data['fields'][frame,held])
        pred=ref.clone()
        active=gate(xy,t)>0
        pred[active]=corrected(ref[active],model,xy[active],t.expand(int(active.sum())))
        if (~active).any(): outside_max=max(outside_max,float((pred[~active]-ref[~active]).abs().max()))
        masks=frame_masks(xy,t,gate)
        methods=[('base',ref),('specialist',pred)]
        if blend_sensors is not None:
            sensor_values=data['fields'][frame,blend_sensors]
            interp=torch.from_numpy(np.einsum('ij,ijk->ik',weights,sensor_values[vertices])).float()
            weight=gate(xy,t)[:,None]
            blend=torch.where(weight>0,ref+weight*(interp-ref),ref)
            methods.extend([('interpolation',interp),('fixed_gate_interpolation_blend',blend)])
        for name,p in methods:
            for region,mask in masks.items():
                key=(name,region)
                if key not in totals: totals[key]=[np.zeros(2),np.zeros(2),0]
                totals[key][0]+=(p[mask]-truth[mask]).double().square().sum(0).numpy()
                totals[key][1]+=truth[mask].double().square().sum(0).numpy()
                totals[key][2]+=int(mask.sum())
            for probe,j in probe_ids.items():
                probe_rows.append(dict(frame=int(frame),time=float(t),probe=probe,
                    node_id=int(held[j]),method=name,u=float(p[j,0]),v=float(p[j,1]),
                    truth_u=float(truth[j,0]),truth_v=float(truth[j,1])))
    rows=[]
    for (name,region),(sse,energy,n) in totals.items():
        for j,c in enumerate('uv'):
            rows.append(dict(method=name,region=region,component=c,samples=n,
                rmse=float(np.sqrt(sse[j]/n)),relative_l2_pct=float(100*np.sqrt(sse[j]/energy[j]))))
    write_csv(out/f'{prefix}_metrics.csv',rows); write_csv(out/f'{prefix}_probes.csv',probe_rows)
    write_json(out/f'{prefix}_identity.json',dict(max_outside_support_delta=outside_max))
    return rows,probe_rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--encoder',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=500)
    parser.add_argument('--reproduce-only',action='store_true')
    args=parser.parse_args(); args.out.mkdir(parents=True,exist_ok=False); out=args.out
    write_json(out/'synthetic_smoke.json',smoke())
    with np.load(args.data,allow_pickle=False) as z: data={k:z[k] for k in z.files}
    assert float(data['re'])==300
    state=torch.load(args.encoder,map_location='cpu',weights_only=False)
    sensors=state['sensors'].numpy(); assert len(np.unique(sensors))==64
    assert data['fields'].shape[1:]==(300084,2)
    base=Encoder(state,len(data['xy']))
    before=digest(args.encoder)
    groups,edges=split_cycles(data['times']); train=np.concatenate(groups[:2]); dev=groups[2]; test=groups[3]
    protocol=json.loads(args.protocol.read_text())
    for key,ix in [('train',train),('validation',dev),('test',test)]:
        assert protocol['groups'][key]['indices']==ix.tolist()
    # Input to the base is same-frame sensor data; never nonsensor velocities.
    with torch.no_grad():
        coeff=base.coefficients(torch.from_numpy(data['fields'][:,sensors]))
    held=np.flatnonzero(~np.isin(np.arange(len(data['xy'])),sensors))
    if args.reproduce_only:
        zero=Correction(Gate())
        rows,_=evaluate(base,coeff,data,held,test,Gate(),zero,out,'base_reproduction')
        for c,expected in [('u',1.0047195337926202),('v',2.0106491982473997)]:
            actual=next(r['relative_l2_pct'] for r in rows if r['method']=='base' and r['region']=='full_field' and r['component']==c)
            assert abs(actual-expected)<.0001,(c,actual,expected)
        write_json(out/'identity.json',dict(base_sha256=before,base_frozen=True,
            scope='Published base-score reproduction only. No specialist fitting or choice uses cycle four.'))
        print('published base scores reproduced',flush=True)
        return
    region=select_region(base,coeff,data['fields'],torch.from_numpy(data['xy']),data['times'],dev,held,out)
    gate=Gate(*REGIONS[region],moving=region=='trailing_edge')
    coverage_info=coverage(gate,torch.from_numpy(data['xy'][sensors]),sensors,out)
    print('selected region',region,'sensor access',coverage_info['distinct_sensor_ids'],flush=True)
    if not coverage_info['distinct_sensor_ids']: raise RuntimeError('No sensor signal: pilot stopped before fitting')
    # Numerical real-model zero/outside identity before fitting, without test targets.
    zero=Correction(gate)
    with torch.no_grad():
        ids=held[::100]
        ref=base.decode(coeff[dev[:1]],ids)[0]
        check=corrected(ref,zero,torch.from_numpy(data['xy'][ids]),torch.full((len(ids),),float(data['times'][dev[0]])))
        assert torch.equal(check,ref)
    write_json(out/'real_initial_identity.json',dict(max_abs_delta=0.,base_frozen=all(not p.requires_grad for p in base.parameters())))
    model=fit(base,coeff,data,sensors,train,dev,gate,out,args.steps)
    # Lock checkpoint before opening nonsensor cycle-four velocities for scoring.
    checkpoint_hash=digest(out/'specialist.pt')
    metadata=dict(base_sha256=before,data_sha256=digest(args.data),encoder=str(args.encoder.resolve()),
        protocol=str(args.protocol.resolve()),cycle_edges=edges.tolist(),
        base_training='POD basis and coefficient targets from dense cycles one and two; epoch selected on dense cycle three',
        correction_training='only 64 existing sensor velocities on cycles one and two',
        test_access='same-frame 64 sensor velocities provided at cycle four; nonsensor cycle four only scored after checkpoint lock',
        instantaneous_trailing_edge='(0.5, 0.25*sin(4*t))',
        normalization='checkpoint observation_mean/observation_scale; POD coefficient_scale and field_mean; physical output velocities',
        fluid_mask='unchanged prepared fixed-grid swept-body exclusion; xy used verbatim',
        temporal_joins='not applicable: replacement encoder has no segmented temporal models',
        checkpoint_before_test_sha256=checkpoint_hash)
    write_json(out/'provenance.json',metadata)
    rows,probes=evaluate(base,coeff,data,held,test,gate,model,out,'cycle4')
    for c,expected in [('u',1.0047195337926202),('v',2.0106491982473997)]:
        actual=next(r['relative_l2_pct'] for r in rows if r['method']=='base' and r['region']=='full_field' and r['component']==c)
        assert abs(actual-expected)<.0001,(c,actual,expected)
    troughs=[]
    for method in ['base','specialist']:
        p=[r for r in probes if r['method']==method and r['probe']=='trailing_edge']
        true=min(p,key=lambda r:r['truth_v']); predicted=min(p,key=lambda r:r['v'])
        troughs.append(dict(method=method,truth_min=true['truth_v'],prediction_at_truth_min=true['v'],
            truth_min_time=true['time'],predicted_min=predicted['v'],predicted_min_time=predicted['time'],
            signed_trough_error=predicted['v']-true['truth_v']))
    write_csv(out/'cycle4_trough.csv',troughs)
    assert digest(args.encoder)==before and digest(out/'specialist.pt')==checkpoint_hash
    print('reproduction and final scoring passed',flush=True)
    print(json.dumps(rows[-2:]),flush=True)


if __name__=='__main__': main()
