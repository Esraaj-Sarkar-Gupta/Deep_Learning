"""Sensor-only fitting/selection; dense truth is opened only by final_score."""
import argparse,copy,csv,hashlib,json,platform
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.patches import Ellipse
from model import Pooled,smoke

HERE=Path(__file__).resolve().parent
CONFIG=dict(seed=20261202,steps=3000,batch_size=32,lr=.002,weight_decay=.0001,
            visible=48,hidden=16,noise_fraction=.05,train_draws=16,dev_draws=4,test_draws=5,
            train_mask_seed=481,train_noise_seed=482,dev_mask_seed=483,dev_noise_seed=484,
            test_mask_seed=485,test_noise_seed=486,batch_seed=487,threads=4,
            selection_every=100,phase_harmonics=[2,4,8,12,16],ridge_alphas=[.001,.1,10.],
            period=float(np.pi/2),wrong_frame_shift=16,field_chunk=16384)


def js(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
def table(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def bank(sensor_readings,times,frames,draws,mask_seed,noise_seed,sigma):
    n=len(frames)*draws
    orders=np.argsort(np.random.default_rng(mask_seed).random((n,64)),axis=1)
    epsilon=np.random.default_rng(noise_seed).normal(size=(n,64,2))*sigma
    local_frames=np.repeat(np.arange(len(frames)),draws)
    return dict(visible=orders[:,:48],hidden=orders[:,48:],
        noisy=(sensor_readings[frames[local_frames]]+epsilon).astype('float32'),
        epsilon=epsilon.astype('float32'),frame=frames[local_frames],
        frame_slot=local_frames,draw=np.tile(np.arange(draws),len(frames)),
        phase=(4*times[frames[local_frames]]).astype('float32'))


def tensors(b,xy):
    row=np.arange(len(b['frame']))[:,None]
    return tuple(torch.from_numpy(x) for x in (
        xy[b['visible']],b['noisy'][row,b['visible']],xy[b['hidden']],
        b['noisy'][row,b['hidden']],b['phase']))


@torch.no_grad()
def noisy_mse(model,t):
    x,v,q,y,p=t
    return float((model(x,v,q,p)-y).square().mean())


def fit_pool(train,dev,xy,mean,scale,out):
    torch.manual_seed(CONFIG['seed']);model=Pooled(mean,scale)
    tr=tensors(train,xy);dv=tensors(dev,xy)
    opt=torch.optim.AdamW(model.parameters(),lr=CONFIG['lr'],weight_decay=CONFIG['weight_decay'])
    rng=torch.Generator().manual_seed(CONFIG['batch_seed'])
    best=noisy_mse(model,dv);best_step=0;state=copy.deepcopy(model.state_dict())
    logs=[];start=perf_counter()
    for step in range(1,CONFIG['steps']+1):
        ix=torch.randint(len(tr[0]),(CONFIG['batch_size'],),generator=rng)
        x,v,q,y,p=(a[ix] for a in tr)
        opt.zero_grad();loss=(model(x,v,q,p)-y).square().mean();loss.backward();opt.step()
        if step%CONFIG['selection_every']==0:
            score=noisy_mse(model,dv)
            logs.append(dict(step=step,train_noisy_masked_mse=float(loss.detach()),dev_noisy_masked_mse=score))
            if score<best:best,best_step,state=score,step,copy.deepcopy(model.state_dict())
            if step%500==0:print('Pooled step',step,'dev noisy MSE',score,flush=True)
    seconds=perf_counter()-start;model.load_state_dict(state);model.eval().requires_grad_(False)
    torch.save(dict(model=state,config=CONFIG,selected_step=best_step),out/'pooled.pt')
    table(out/'training.csv',logs)
    return model,dict(seconds=seconds,selected_step=best_step,dev_noisy_masked_mse=best,
        parameters=sum(p.numel() for p in model.parameters()),
        rule='minimum physical noisy masked-sensor MSE on frozen cycle-three cases, checked every 100 steps; earliest minimum including step zero')


def phase_features(phase,h):
    return np.column_stack([np.ones(len(phase)),*[f(k*phase) for k in range(1,h+1) for f in (np.sin,np.cos)]])


def interp_geometry(source,target):
    tri=mtri.Triangulation(*source.T);tid=tri.get_trifinder()(*target.T);inside=tid>=0
    vertices=np.empty((len(target),3),int);w=np.zeros((len(target),3))
    vertices[inside]=tri.triangles[tid[inside]];p=source[vertices[inside]].astype(float)
    a,b=p[:,0]-p[:,2],p[:,1]-p[:,2];c=target[inside]-p[:,2]
    det=a[:,0]*b[:,1]-a[:,1]*b[:,0]
    w[inside,0]=(c[:,0]*b[:,1]-c[:,1]*b[:,0])/det
    w[inside,1]=(a[:,0]*c[:,1]-a[:,1]*c[:,0])/det
    w[inside,2]=1-w[inside,:2].sum(1)
    missing=np.flatnonzero(~inside)
    for start in range(0,len(missing),4096):
        ix=missing[start:start+4096];nearest=((target[ix,None]-source)**2).sum(-1).argmin(-1)
        vertices[ix]=nearest[:,None];w[ix,0]=1
    return vertices,w,inside


def interpolate(geometry,values):
    vertices,w,_=geometry
    return np.einsum('ij,ijk->ik',w,values[vertices])


def hidden_spatial(b,xy):
    pred=[];inside=[]
    for i in range(len(b['frame'])):
        g=interp_geometry(xy[b['visible'][i]],xy[b['hidden'][i]])
        pred.append(interpolate(g,b['noisy'][i,b['visible'][i]]));inside.append(g[2])
    return np.array(pred),np.array(inside)


def ridge_features(b,mean,scale):
    vis=np.zeros((len(b['frame']),64),bool)
    np.put_along_axis(vis,b['visible'],True,axis=1)
    values=np.where(vis[...,None],(b['noisy']-mean)/scale,0)
    return np.column_stack((values.reshape(len(vis),128),vis,
            np.sin(b['phase']),np.cos(b['phase']),np.ones(len(vis))))


def fit_baselines(train,dev,xy,mean,scale,out):
    row=np.arange(len(dev['frame']))[:,None];target=dev['noisy'][row,dev['hidden']]
    spatial,inside=hidden_spatial(dev,xy)
    losses={'spatial':float(np.mean((spatial-target)**2)),
            'training_mean':float(np.mean((mean-target)**2))}
    # Every permitted noisy training reading is shared, including masked labels.
    phase_rows=[];phase_best=None
    for h in CONFIG['phase_harmonics']:
        x=phase_features(train['phase'].astype(float),h)
        penalty=np.eye(x.shape[1])*.001;penalty[0,0]=0
        beta=np.linalg.solve(x.T@x+penalty,x.T@train['noisy'].reshape(len(x),128))
        values=(phase_features(dev['phase'].astype(float),h)@beta).reshape(-1,64,2)
        loss=float(np.mean((values[row,dev['hidden']]-target)**2))
        phase_rows.append(dict(harmonics=h,dev_noisy_masked_mse=loss))
        if phase_best is None or loss<phase_best[0]:phase_best=(loss,h,beta)
    losses['sensor_phase']=phase_best[0]
    x=torch.from_numpy(ridge_features(train,mean,scale)).double()
    dx=ridge_features(dev,mean,scale)
    y=torch.from_numpy(((train['noisy']-mean)/scale).astype(float))
    mask=np.ones((len(x),64),bool);np.put_along_axis(mask,train['visible'],False,axis=1)
    solutions={alpha:np.empty((x.shape[1],64,2)) for alpha in CONFIG['ridge_alphas']}
    for sensor in range(64):
        use=torch.from_numpy(mask[:,sensor]);xx=x[use];yy=y[use,sensor]
        gram=xx.T@xx;rhs=xx.T@yy
        for alpha in solutions:
            penalty=torch.eye(x.shape[1],dtype=torch.float64)*alpha;penalty[-1,-1]=0
            solutions[alpha][:,sensor]=torch.linalg.solve(gram+penalty,rhs).numpy()
    ridge_rows=[];ridge_best=None
    for alpha,beta in solutions.items():
        values=np.einsum('ij,jsk->isk',dx,beta)*scale+mean
        loss=float(np.mean((values[row,dev['hidden']]-target)**2))
        ridge_rows.append(dict(alpha=alpha,dev_noisy_masked_mse=loss))
        if ridge_best is None or loss<ridge_best[0]:ridge_best=loss,alpha,beta
    losses['ridge']=ridge_best[0]
    table(out/'phase_selection.csv',phase_rows);table(out/'ridge_selection.csv',ridge_rows)
    np.savez(out/'baselines.npz',phase_beta=phase_best[2],phase_harmonics=phase_best[1],
             ridge_beta=ridge_best[2],ridge_alpha=ridge_best[1],mean=mean,scale=scale)
    # Ridge lacks a specified field decoder, so cannot be the field-map comparator.
    strongest=min(['spatial','sensor_phase','training_mean'],key=losses.get)
    info=dict(dev_noisy_masked_mse=losses,phase_harmonics=phase_best[1],ridge_alpha=ridge_best[1],
              strongest_field_capable_baseline=strongest,
              selection='cycle-three noisy hidden targets only; no clean values or dense fields')
    js(out/'baseline_selection.json',info)
    return phase_best,ridge_best,info


class Metrics:
    def __init__(self):self.items={}
    def add(self,task,method,region,coverage,pred,true,mask,draw,frame):
        key=(task,method,region,coverage)
        if not mask.any():return
        err=(pred[mask].astype(float)-true[mask].astype(float))**2
        sse=err.sum(0);energy=(true[mask].astype(float)**2).sum(0);count=int(mask.sum())
        if key not in self.items:self.items[key]=[np.zeros((5,2)),np.zeros((5,2)),np.zeros(5),np.zeros((64,2)),np.zeros((64,2)),np.zeros(64)]
        a=self.items[key];a[0][draw]+=sse;a[1][draw]+=energy;a[2][draw]+=count
        a[3][frame]+=sse;a[4][frame]+=energy;a[5][frame]+=count
    def save(self,out):
        summary=[];draws=[];frames=[]
        for key,(s,e,n,fs,fe,fn) in self.items.items():
            for j,c in enumerate('uv'):
                rmse=np.sqrt(s[:,j]/n);rel=100*np.sqrt(s[:,j]/e[:,j])
                valid=fn>0
                frm=np.sqrt(fs[valid,j]/fn[valid]);frl=100*np.sqrt(fs[valid,j]/fe[valid,j])
                common=dict(task=key[0],method=key[1],region=key[2],coverage=key[3],component=c)
                summary.append(dict(**common,samples=int(n.sum()),rmse=float(np.sqrt(s[:,j].sum()/n.sum())),
                    relative_l2_pct=float(100*np.sqrt(s[:,j].sum()/e[:,j].sum())),
                    across_draw_rmse_sd=float(rmse.std(ddof=1)),across_draw_l2_sd_pct=float(rel.std(ddof=1)),
                    across_frame_rmse_sd=float(frm.std(ddof=1)),across_frame_l2_sd_pct=float(frl.std(ddof=1))))
                draws.extend(dict(**common,draw=i,rmse=float(rmse[i]),relative_l2_pct=float(rel[i])) for i in range(5))
                frames.extend(dict(**common,frame_slot=int(i),rmse=float(frm[k]),relative_l2_pct=float(frl[k])) for k,i in enumerate(np.flatnonzero(valid)))
        table(out/'metrics.csv',summary);table(out/'draw_metrics.csv',draws);table(out/'frame_metrics.csv',frames)
        table(out/'compact_results.csv',[r for r in summary if r['coverage']=='all' and
              (r['region']=='all_hidden' or r['region']=='full_field')])
        return summary


def regions(xy,time):
    x,y=xy.T
    return dict(full_field=np.ones(len(x),bool),
        trailing_edge=(x>=.25)&(x<.8)&(abs(y-.25*np.sin(4*time))<=.3),
        near_wake=(x>=.8)&(x<2.5)&(abs(y)<=.6))


@torch.inference_mode()
def full_decode(model,xy,phase,latent):
    pieces=[]
    for chunk in xy.split(CONFIG['field_chunk']):
        pieces.append(model.decode(chunk,torch.full((len(chunk),),float(phase)),latent.expand(len(chunk),-1)))
    return torch.cat(pieces).numpy()


@torch.inference_mode()
def final_score(model,test,xy,fields,times,sensors,held,phase_fit,ridge_fit,mean,scale,selection,out):
    # This is the only stage that reads clean dev/test targets for metric computation.
    sensor_xy=xy[sensors];field_xy=xy[held];bank_t=tensors(test,sensor_xy)
    x,v,q,_,p=bank_t
    start=perf_counter();latents=model.encode(x,v);encoding_seconds=perf_counter()-start
    test_frames=np.unique(test['frame'])
    source_slot=(test['frame_slot']+CONFIG['wrong_frame_shift'])%len(test_frames)
    wrong_source=test_frames[source_slot]
    wrong_readings=fields[np.ix_(wrong_source,sensors)]+test['epsilon']
    row=np.arange(len(test['frame']))[:,None]
    wrong_v=torch.from_numpy(wrong_readings[row,test['visible']].astype('float32'))
    wrong_latents=model.encode(x,wrong_v)
    hidden_pred=model.decode(q,p[:,None].expand(q.shape[:2]),latents[:,None].expand(-1,16,-1)).numpy()
    wrong_hidden=model.decode(q,p[:,None].expand(q.shape[:2]),wrong_latents[:,None].expand(-1,16,-1)).numpy()
    phase_values=(phase_features(test['phase'].astype(float),phase_fit[1])@phase_fit[2]).reshape(-1,64,2)
    ridge_values=np.einsum('ij,jsk->isk',ridge_features(test,mean,scale),ridge_fit[2])*scale+mean
    phase_geometry=interp_geometry(sensor_xy,field_xy)
    metrics=Metrics();coverage_rows=[];decoder_seconds=0.
    map_sse=np.zeros((2,len(held),2));coordinate_tensor=torch.from_numpy(field_xy)
    comparator=selection['strongest_field_capable_baseline']
    for i,frame in enumerate(test['frame']):
        vis=test['visible'][i];hidden=test['hidden'][i];draw=int(test['draw'][i]);slot=int(test['frame_slot'][i])
        combined=np.concatenate((sensor_xy[hidden],field_xy))
        geometry=interp_geometry(sensor_xy[vis],combined)
        spatial=interpolate(geometry,test['noisy'][i,vis])
        hidden_true=fields[frame,sensors[hidden]]
        hidden_methods=dict(pooled=hidden_pred[i],wrong_frame=wrong_hidden[i],spatial=spatial[:16],
            sensor_phase=phase_values[i,hidden],ridge=ridge_values[i,hidden],
            training_mean=np.broadcast_to(mean,(16,2)),raw_noisy=test['noisy'][i,hidden])
        hidden_masks={'all_hidden':np.ones(16,bool),**{k:v for k,v in regions(sensor_xy[hidden],times[frame]).items() if k!='full_field'}}
        for method,pred in hidden_methods.items():
            for region,mask in hidden_masks.items():
                metrics.add('hidden',method,region,'all',pred,hidden_true,mask,draw,slot)
                metrics.add('hidden',method,region,'common_hull',pred,hidden_true,mask&geometry[2][:16],draw,slot)
        begin=perf_counter();pooled=full_decode(model,coordinate_tensor,p[i],latents[i]);decoder_seconds+=perf_counter()-begin
        wrong=full_decode(model,coordinate_tensor,p[i],wrong_latents[i])
        phase_field=interpolate(phase_geometry,phase_values[i])
        full_methods=dict(pooled=pooled,wrong_frame=wrong,spatial=spatial[16:],sensor_phase=phase_field,
                          training_mean=np.broadcast_to(mean,pooled.shape))
        truth=fields[frame,held];masks=regions(field_xy,times[frame]);common=geometry[2][16:]&phase_geometry[2]
        for method,pred in full_methods.items():
            for region,mask in masks.items():
                metrics.add('field',method,region,'all',pred,truth,mask,draw,slot)
                metrics.add('field',method,region,'common_hull',pred,truth,mask&common,draw,slot)
        map_sse[0]+=(pooled.astype(float)-truth)**2
        map_sse[1]+=(full_methods[comparator].astype(float)-truth)**2
        coverage_rows.append(dict(frame=int(frame),draw=draw,visible=48,hidden_spatial_hull_fraction=float(geometry[2][:16].mean()),
            field_spatial_hull_fraction=float(geometry[2][16:].mean()),field_phase64_hull_fraction=float(phase_geometry[2].mean()),
            wrong_source_frame=int(wrong_source[i]),phase_shift_rad=float((4*(times[wrong_source[i]]-times[frame]))%(2*np.pi))))
        if (i+1)%40==0:print('Scored',i+1,'/',len(test['frame']),'frame/draw cases',flush=True)
    summary=metrics.save(out);table(out/'coverage_and_wrong_frames.csv',coverage_rows)
    delta=np.sqrt(map_sse[0]/len(test['frame']))-np.sqrt(map_sse[1]/len(test['frame']))
    np.savez_compressed(out/'field_error_map.npz',xy=field_xy,pooled_minus_baseline_rmse=delta,baseline=comparator)
    plot_map(field_xy,delta,comparator,out)
    timing_repeats=[]
    for rep in range(9):
        start=perf_counter();latent=model.encode(x[:1],v[:1])[0]
        full_decode(model,coordinate_tensor,p[0],latent)
        elapsed=perf_counter()-start
        if rep>=2:timing_repeats.append(elapsed*1000)
    js(out/'cost.json',dict(parameters=sum(a.numel() for a in model.parameters()),checkpoint_bytes=(out/'pooled.pt').stat().st_size,
        cpu_threads=4,single_frame_full_field_median_ms=float(np.median(timing_repeats)),single_frame_repeats_ms=timing_repeats,
        test_cached_encoding_ms_per_case=encoding_seconds*1000/len(test['frame']),
        test_cached_decoding_ms_per_case=decoder_seconds*1000/len(test['frame']),
        nodes=len(held),chunk=CONFIG['field_chunk'],timing='resident model; include one frame encoding and chunked full-field decoding; exclude data loading/metrics'))
    return summary


def plot_map(xy,delta,baseline,out):
    fig,axes=plt.subplots(2,1,figsize=(11,7),layout='constrained')
    for j,ax in enumerate(axes):
        lim=max(float(np.percentile(abs(delta[:,j]),98)),1e-5)
        im=ax.scatter(*xy.T,c=delta[:,j],s=1,cmap='RdBu_r',vmin=-lim,vmax=lim,rasterized=True)
        for center in [-.25,.25]:ax.add_patch(Ellipse((0,center),1,.125,fill=False,color='black',lw=.6))
        ax.set(xlabel='x/c',ylabel='y/c',aspect='equal',title=f'{"uv"[j]}: pooled minus {baseline} RMSE; blue favors pooled')
        fig.colorbar(im,ax=ax,label='Velocity RMSE difference',extend='both')
    fig.suptitle('Cycle four, all 5 noise/mask draws; colors clipped at 98th percentile')
    fig.savefig(out/'gain_loss_map.png',dpi=170);plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,default=HERE.parents[2]);p.add_argument('--out',type=Path,default=HERE/'results')
    a=p.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4)
    js(out/'smoke.json',smoke());js(out/'config.json',CONFIG)
    source=a.project/'PINN/runs/airfoil_local';data_path=source/'prepared.npz';protocol_path=source/'later_cycle/protocol.json'
    with np.load(data_path,allow_pickle=False) as z:data={k:z[k] for k in z.files}
    protocol=json.loads(protocol_path.read_text());sensors=np.array(protocol['sensors'])
    with np.load(source/'full/sensors.npz',allow_pickle=False) as z:assert np.array_equal(sensors,z['sensors'])
    groups={k:np.array(protocol['groups'][k]['indices']) for k in ['train','validation','test']}
    assert [len(groups[k]) for k in groups]==[128,64,64]
    fields=data['fields'];times=data['times'];xy=data['xy'];assert float(data['re'])==300
    # Only sensor data reaches construction, fitting, normalization, and selection.
    sensor_values=fields[:,sensors]
    sigma=CONFIG['noise_fraction']*sensor_values[groups['train']].astype(float).std(axis=(0,1))
    banks={}
    for label,split in [('train','train'),('dev','validation'),('test','test')]:
        b=bank(sensor_values,times,groups[split],CONFIG[label+'_draws'],CONFIG[label+'_mask_seed'],CONFIG[label+'_noise_seed'],sigma)
        banks[label]=b;np.savez_compressed(out/(label+'_cases.npz'),**b)
    mean=banks['train']['noisy'].mean(axis=(0,1));scale=banks['train']['noisy'].std(axis=(0,1)).clip(.01)
    # Explicitly audit that ridge cannot see either component of a masked target.
    tiny={k:v[:8].copy() for k,v in banks['train'].items()}
    features=ridge_features(tiny,mean,scale)
    tiny['noisy'][np.arange(8)[:,None],tiny['hidden']]+=10000
    assert np.array_equal(features,ridge_features(tiny,mean,scale))
    js(out/'architecture_and_checks.json',dict(token_mlp=[4,32,16],latent=16,pool='mean',
        decoder=[20,32,32,2],activation='tanh',
        query_features='x/6, y/1.5, sin(4t), cos(4t), cached latent',
        fit_loss='physical u,v MSE on 16 noisy hidden targets only',
        ridge_hidden_target_mutation_max_feature_delta=0.,
        training_sensor_reading_draws_per_frame=16,
        checkpoint_selection='only frozen noisy hidden targets from cycle three',
        selection_excludes_clean_targets_and_dense_fields=True))
    js(out/'normalization.json',dict(mean=mean.tolist(),scale=scale.tolist(),noise_sigma_uv=sigma.tolist(),
        noise_scale_source='component std across training frames and 64 sensor sites only',normalization_source='noisy training sensor bank only'))
    print('Sensor noise scales',sigma,flush=True)
    model,training=fit_pool(banks['train'],banks['dev'],xy[sensors],mean,scale,out)
    js(out/'training_cost.json',training)
    phase_fit,ridge_fit,selection=fit_baselines(banks['train'],banks['dev'],xy[sensors],mean,scale,out)
    print('Baselines selected',selection,flush=True)
    locks={p.name:sha(p) for p in [out/'pooled.pt',out/'baselines.npz']}
    js(out/'protocol.json',dict(config=CONFIG,model_locks_before_clean_scoring=locks,
        data_sha256=sha(data_path),split_sha256=sha(protocol_path),sensor_ids=sensors.tolist(),
        frames={k:v.tolist() for k,v in groups.items()},
        inputs='48 current noisy sensors, fixed chord-unit coordinates; decoder knows absolute prescribed plunge phase',
        fitting='noisy hidden targets at original 64 sensor sites; dense fields and clean targets never enter fitting or selection',
        full_field='all 300020 original nonsensor fluid nodes; nearest fallback included in all comparison; common_hull uses identical visible48 intersection mask for every method',
        references={'dense_encoder_clean64':{'u_pct':1.0047195338,'v_pct':2.0106491982,'source':'previous dense-trained checkpoint; separately labeled, not matched'},
                    'dense_phase_zero_live':{'u_pct':.2125,'v_pct':.5234,'source':'previous result supplied by user; not rerun here; dense supervision, not matched'}},
        same_case='Cycle-four outcomes previously informed direction; same-case benchmark, not an untouched research test',
        environment=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__)))
    held=np.flatnonzero(~np.isin(np.arange(len(xy)),sensors))
    final_score(model,banks['test'],xy,fields,times,sensors,held,phase_fit,ridge_fit,mean,scale,selection,out)
    for name,value in locks.items():assert sha(out/name)==value
    print('Sensor-only pilot and all baselines completed',flush=True)


if __name__=='__main__':main()
