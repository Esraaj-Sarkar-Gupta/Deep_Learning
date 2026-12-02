"""Reproduction pilot; train/evaluate with manifest-frozen observation task."""
import argparse,copy,csv,hashlib,io,json,os,platform,time,zipfile
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from model import MBPINN,residual,gradient,surface,fluid,routes,predict

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
DATA=ROOT/'PINN/runs/airfoil_local/prepared.npz'
ARCHIVE=ROOT/'300_1pt0.zip'
def js(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def table(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def memory():
    """Whole-process peak resident bytes, including Python and data preparation."""
    import os
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('faults',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ['peak_working_set','working_set','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile']]
        c=Counters();c.cb=ctypes.sizeof(c)
        f=ctypes.windll.psapi.GetProcessMemoryInfo
        f.argtypes=[wintypes.HANDLE,ctypes.c_void_p,wintypes.DWORD]
        if f(wintypes.HANDLE(-1),ctypes.byref(c),c.cb):return int(c.peak_working_set)
        return None
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)

def smoke(out,device):
    torch.manual_seed(20261202)
    bounds=[[-1.5,-1.5,36.2112],[6.,1.5,39.36]]
    model=MBPINN(bounds).to(device)
    class TaylorGreen(torch.nn.Module):
        def forward(self,q):
            x,y,t=q.split(1,1);a=torch.exp(-2*t/300.)
            return torch.cat([-x.cos()*y.sin()*a,x.sin()*y.cos()*a,-.25*((2*x).cos()+(2*y).cos())*a*a],1)
    q=torch.rand(32,3,dtype=torch.float64,device=device)
    analytic=float(residual(TaylorGreen(),q).detach().abs().max());assert analytic<1e-10
    class ReversePressure(TaylorGreen):
        def forward(self,q):
            value=super().forward(q)
            return torch.cat([value[:,:2],-value[:,2:3]],1)
    wrong_sign=float(residual(ReversePressure(),q.clone()).detach().abs().max());assert wrong_sign>.1
    # Explicit time-dependent motion feature remains attached to raw t.
    q=torch.rand(16,3,dtype=torch.float64,device=device,requires_grad=True)
    yb=.25*(4*q[:,2:3]).sin()
    chain=float((gradient(yb,q)[:,2]-(4*q[:,2]).cos()).detach().abs().max());assert chain<1e-12
    t=torch.linspace(36.2112,39.36,1000,device=device);theta=torch.linspace(0,2*torch.pi,1000,device=device)
    wall,uv=surface(t,theta)
    assert not fluid(wall,buffer=1e-5).any()
    eps=1e-3;plus,_=surface(t+eps,theta);minus,_=surface(t-eps,theta)
    # float32 absolute-time subtraction warrants tolerance of a few per mille.
    wallfd=float(((plus[:,:2]-minus[:,:2])/(2*eps)-uv).abs().max());assert wallfd<.003
    # Raw-coordinate derivatives through affine input normalization.
    q=torch.tensor([[.7,.2,37.]],device=device,requires_grad=True)
    d=gradient(model(q)[:,0:1],q).detach();fd=[]
    for j in range(3):
        delta=torch.zeros_like(q);delta[:,j]=1e-3
        fd.append(((model(q+delta)[:,0]-model(q-delta)[:,0])/.002).item())
    fd_error=float((d-torch.tensor([fd],device=device)).abs().max());assert fd_error<.001
    torch.save(dict(state=model.state_dict(),bounds=bounds),out/'smoke_reload.pt')
    clone=MBPINN(bounds).to(device);clone.load_state_dict(torch.load(out/'smoke_reload.pt',map_location=device,weights_only=False)['state'])
    assert torch.equal(model(q),clone(q))
    later=MBPINN([[-1.5,-1.5,37.7856],[6,1.5,39.36]]).to(device)
    # Transfer parameters only; normalization buffers describe each local slab.
    for a,b in zip(later.parameters(),model.parameters()):a.data.copy_(b.data)
    assert all(torch.equal(a,b) for a,b in zip(later.parameters(),model.parameters()))
    edge=[36.2112,37.7856,39.36]
    assert routes(torch.tensor(edge,device=device),edge).tolist()==[0,1,1]
    rows=[]
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    for _ in range(10):
        q=torch.rand(64,3,device=device)*torch.tensor([7.5,3.,3.1488],device=device)+torch.tensor([-1.5,-1.5,36.2112],device=device)
        q=q[fluid(q,.01)]
        loss=residual(model,q).square().mean()+model(wall[:32]).square().mean()
        model.zero_grad();loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    if device.type=='cuda':torch.cuda.synchronize()
    elapsed=(time.perf_counter()-start)/10
    independent=np.random.default_rng(1107).uniform([-1.5,-1.5,36.2112],[6,1.5,39.36],(10000,3))
    chosen=independent[fluid(torch.tensor(independent),.01).numpy()]
    level=(chosen[:,0]/.5)**2+((chosen[:,1]-.25*np.sin(4*chosen[:,2]))/.0625)**2
    assert level.min()>1
    result=dict(analytic_ns_max_error=analytic,reversed_pressure_sign_residual_max=wrong_sign,
        fluid_sampler_min_actual_ellipse_level=float(level.min()),solid_exclusion_passed=True,
        motion_time_chain_error=chain,wall_velocity_fd_max_error=wallfd,
        normalized_decoder_fd_max_error=fd_error,reload_exact=True,weight_transfer_exact=True,routing_passed=True,
        finite_gradients=True,parameters=sum(p.numel() for p in model.parameters()),
        residual64_backward_seconds=elapsed,process_peak_resident_bytes=memory(),cuda_peak_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None)
    js(out/'smoke.json',result);print('Smoke:',result,flush=True)

def prepare(out,cfg):
    with np.load(DATA) as z:xy=z['xy'];times=z['times'];re=float(z['re'])
    assert re==300
    observed=np.array([0,32,64,96,128]);edges=times[[0,64,128]]
    ux=np.unique(xy[:,0]);uy=np.unique(xy[:,1])
    coarse=(np.searchsorted(ux,xy[:,0])%4==0)&(np.searchsorted(uy,xy[:,1])%4==0)
    ids=np.flatnonzero(coarse);inlet=ids[xy[ids,0]==xy[ids,0].min()]
    withheld=np.setdiff1d(np.arange(129),observed)
    # Before reading any withheld velocities: choose midpoint of first bulk gap.
    figure_frame=int(withheld[np.argmin(abs(times[withheld]-(times[0]+times[32])/2))])
    physics_times=np.linspace(edges[0],edges[-1],81)
    manifest=dict(observed_frames=observed.tolist(),observed_times=times[observed].tolist(),
        withheld_frames=withheld.tolist(),withheld_times=times[withheld].tolist(),segment_edges=edges.tolist(),
        period=float(np.pi/2),actual_cycles=float((edges[-1]-edges[0])/(np.pi/2)),
        phase_at_edges=(4*edges%(2*np.pi)).tolist(),bulk_spacing_over_T=(np.diff(times[observed])/(np.pi/2)).tolist(),
        coarse_grid_stride=4,spatial_samples=len(ids),inlet_samples=len(inlet),
        physics_times=physics_times.tolist(),physics_dt_over_T=float((physics_times[1]-physics_times[0])/(np.pi/2)),
        figure_frame=figure_frame,figure_rule='nearest withheld timestamp to midpoint of first two observed frames, before reading withheld values',
        scoring='all original prepared swept-safe fluid nodes common to all methods; intermediate timestamps only; equal node weighting',
        deviations=['nearest exported half-period snapshots; interval contains 2.0046 rather than exactly 2 cycles',
                    'original swept-safe crop retained for common scoring/bulk; instantaneous fluid region for PDE',
                    '4x coarsening in both grid axes, no vorticity-biased undersampling',
                    'truncated inlet observed at the same five frames, not assumed uniform freestream there'])
    js(out/'manifest.json',manifest)
    np.savez(out/'samples.npz',spatial_ids=ids,inlet_ids=inlet,observed_frames=observed,physics_times=physics_times)
    # Only the five observed velocity fields enter the training artifact.
    with np.load(DATA) as z:obs=z['fields'][observed][:,ids,:2]
    np.savez_compressed(out/'observations.npz',xy=xy[ids],velocity=obs,times=times[observed],inlet_local=np.flatnonzero(np.isin(ids,inlet)))
    with zipfile.ZipFile(ARCHIVE) as z:
        raw=np.loadtxt(io.BytesIO(z.read('300_1pt0/Spatial_files/AllinOne181056.dat')),skiprows=1)
        inlet_raw=raw[raw[:,0]==raw[:,0].min(),2:4]
        assert np.array_equal(inlet_raw,np.broadcast_to([1.,0.],inlet_raw.shape))
        evidence={name:hashlib.sha256(z.read('300_1pt0/'+name)).hexdigest() for name in ['convert_add_body_position.py','plot_three_timestamps.py']}
    js(out/'case_verification.json',dict(reynolds=300,reynolds_evidence='explicit user-confirmed Re=300; prepared scalar agrees; raw archive itself omits Reynolds metadata',
        chord=1,freestream=1,viscosity=1/300,units='x/c,y/c,t Uinf/c; u/Uinf,v/Uinf; p/(rho Uinf^2)',
        unit_evidence='archive geometry/motion, raw uniform inflow u=1,v=0, case reduced frequency k=4; consistent with standard nondimensional IBM convention; original solver input deck unavailable',
        geometry=dict(a=.5,b=.0625),motion='yb=.25*sin(4*t), xb=0',wall_velocity='u=0, v=cos(4*t)',
        no_slip_evidence='moving rigid no-slip surface in cited IBA formulation; enforce analytic markers; nearby IBM nodes are not exact wall measurements',
        inlet='raw upstream boundary verified (1,0); truncated training inlet uses actual observed boundary velocities instead of assuming freestream',
        pressure='unidentified fifth raw scalar discarded; no pressure-reference metric or solver pressure-sign assertion',
        implemented_pressure_sign='+grad p in residual; physical pressure per governing Eq 3, not printed Eqs 11–12',archive_script_sha256=evidence))
    return manifest

def batch(model,obs,manifest,interval,cfg,rng):
    lo,hi=interval;times=obs['times'];valid=np.flatnonzero((times>=lo-1e-8)&(times<=hi+1e-8))
    fi=rng.choice(valid,cfg['bulk_batch']);si=rng.integers(len(obs['xy']),size=cfg['bulk_batch'])
    device=next(model.parameters()).device
    def tensor(a):return torch.as_tensor(a,dtype=torch.float32,device=device)
    q=tensor(np.column_stack([obs['xy'][si],times[fi]]));target=tensor(obs['velocity'][fi,si])
    bulk=(model(q)[:,:2]-target).square().sum(1).mean()
    fi=rng.choice(valid,cfg['inlet_batch']);si=rng.choice(obs['inlet_local'],cfg['inlet_batch'])
    q=tensor(np.column_stack([obs['xy'][si],times[fi]]));target=tensor(obs['velocity'][fi,si])
    inlet=(model(q)[:,:2]-target).square().sum(1).mean()
    pt=np.array(manifest['physics_times']);pt=pt[(pt>=lo-1e-8)&(pt<=hi+1e-8)]
    t=tensor(rng.choice(pt,cfg['wall_batch']));theta=tensor(rng.uniform(0,2*np.pi,len(t)))
    wq,wy=surface(t,theta);wall=(model(wq)[:,:2]-wy).square().sum(1).mean()
    # Independent uniform Eulerian points; reject instantaneous solid plus IBM margin.
    pieces=[];n=0
    while n<cfg['physics_batch']:
        q=tensor(np.column_stack([rng.uniform(-1.5,6,cfg['physics_batch']),rng.uniform(-1.5,1.5,cfg['physics_batch']),rng.choice(pt,cfg['physics_batch'])]))
        q=q[fluid(q,cfg['solid_buffer'])];pieces.append(q);n+=len(q)
    q=torch.cat(pieces)[:cfg['physics_batch']];r=residual(model,q,300)
    continuity=r[:,0].square().mean();mx=r[:,1].square().mean();my=r[:,2].square().mean()
    # Pressure is determined only up to an arbitrary function of t: point gauge.
    gaugeq=torch.stack([torch.full_like(t,6),torch.full_like(t,1.5),t],1)
    gauge=model(gaugeq)[:,2].square().mean()
    terms=dict(bulk=bulk,inlet=inlet,wall=wall,continuity=continuity,momentum_x=mx,momentum_y=my,gauge=gauge)
    loss=bulk+inlet+cfg['wall_weight']*wall+cfg['fluid_weight']*(continuity+mx+my)+cfg['gauge_weight']*gauge
    return loss,terms

def train(out,cfg,manifest,device):
    obs=dict(np.load(out/'observations.npz'));edges=manifest['segment_edges'];allstats={}
    for method,intervals in [('M0',[[edges[0],edges[-1]]]),('M2',[edges[:2],edges[1:]])]:
        rng=np.random.default_rng(cfg['seed']);torch.manual_seed(cfg['seed']);previous=None;logs=[];stats=[]
        for j,interval in enumerate(intervals):
            bounds=[[-1.5,-1.5,interval[0]],[6.,1.5,interval[1]]]
            model=MBPINN(bounds).to(device)
            transfer=0.
            if previous is not None:
                for a,b in zip(model.parameters(),previous.parameters()):a.data.copy_(b.data)
                transfer=max(float((a-b).detach().abs().max()) for a,b in zip(model.parameters(),previous.parameters()))
            steps=cfg['updates_per_network'][method]
            optimizer=torch.optim.Adam(model.parameters(),lr=.001)
            start=time.perf_counter()
            for step in range(steps):
                lr=[.001,.0005,.0001][min(2,3*step//steps)]
                for group in optimizer.param_groups:group['lr']=lr
                loss,terms=batch(model,obs,manifest,interval,cfg,rng)
                optimizer.zero_grad();loss.backward();optimizer.step()
                if (step+1)%cfg['log_every']==0 or step==0:
                    row=dict(segment=j,update=step+1,total_update=j*steps+step+1,lr=lr,total=float(loss.detach()),**{k:float(v.detach()) for k,v in terms.items()})
                    logs.append(row);print(method,j,step+1,row['total'],flush=True)
            if device.type=='cuda':torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            # Final weights, not best held-out score; required for sequential transfer.
            torch.save(dict(state=model.state_dict(),bounds=bounds,config=cfg,segment=j,interval=interval,steps=steps),out/f'{method}_segment{j}.pt')
            stats.append(dict(segment=j,steps=steps,seconds=elapsed,transfer_max_delta=transfer,parameters=sum(p.numel() for p in model.parameters()),process_peak_resident_bytes=memory()))
            previous=model
        table(out/(method+'_losses.csv'),logs);allstats[method]=stats
    js(out/'training_cost.json',allstats)

def load_models(out,device):
    result={}
    for name,n in [('M0',1),('M2',2)]:
        models=[]
        for j in range(n):
            checkpoint=torch.load(out/f'{name}_segment{j}.pt',map_location=device,weights_only=False)
            model=MBPINN(checkpoint['bounds']).to(device);model.load_state_dict(checkpoint['state']);model.eval();models.append(model)
        result[name]=models
    return result

def geometry(source,target):
    tri=mtri.Triangulation(*source.T);index=tri.get_trifinder()(*target.T);inside=index>=0
    vertices=tri.triangles[index.clip(0)];p=source[vertices];a=p[:,0]-p[:,2];b=p[:,1]-p[:,2];c=target-p[:,2]
    det=a[:,0]*b[:,1]-a[:,1]*b[:,0];w=np.empty((len(target),3))
    w[:,0]=(c[:,0]*b[:,1]-c[:,1]*b[:,0])/det;w[:,1]=(a[:,0]*c[:,1]-a[:,1]*c[:,0])/det;w[:,2]=1-w[:,0]-w[:,1]
    return vertices,w,inside

def evaluate(out,device):
    manifest=json.loads((out/'manifest.json').read_text());models=load_models(out,device);obs=dict(np.load(out/'observations.npz'))
    locks={p.name:sha(p) for p in out.glob('*segment*.pt')};js(out/'locks_before_scoring.json',locks)
    with np.load(DATA) as z:xy=z['xy'];times=z['times'];fields=z['fields']
    vertices,w,common=geometry(obs['xy'],xy)
    # Same coarse observed velocities and same static Eulerian query grid for LI.
    interpolated=np.einsum('ni,tnic->tnc',w,obs['velocity'][:,vertices])
    frames=manifest['withheld_frames'];edges=manifest['segment_edges'];metrics={};perframe=[];picture={};inference={}
    def add(method,region,pred,true,mask,frame):
        error=(pred[mask].astype(float)-true[mask].astype(float))**2;s=error.sum(0);e=(true[mask].astype(float)**2).sum(0);n=int(mask.sum())
        if n==0:return
        key=(method,region)
        if key not in metrics:metrics[key]=[np.zeros(2),np.zeros(2),0,[]]
        a=metrics[key];a[0]+=s;a[1]+=e;a[2]+=n;a[3].append(100*np.sqrt(s/np.maximum(e,1e-30)))
        perframe.append(dict(method=method,region=region,frame=frame,time=float(times[frame]),u_rmse=float(np.sqrt(s[0]/n)),v_rmse=float(np.sqrt(s[1]/n)),u_l2_pct=float(100*np.sqrt(s[0]/e[0])),v_l2_pct=float(100*np.sqrt(s[1]/e[1]))))
    for index,frame in enumerate(frames):
        t=times[frame];hi=np.searchsorted(obs['times'],t);lo=hi-1;alpha=(t-obs['times'][lo])/(obs['times'][hi]-obs['times'][lo])
        preds={'interpolation':(1-alpha)*interpolated[lo]+alpha*interpolated[hi]}
        q=torch.as_tensor(np.column_stack([xy,np.full(len(xy),t)]),dtype=torch.float32,device=device)
        for name,nets in models.items():
            start=time.perf_counter()
            preds[name]=torch.cat([predict(nets,chunk,edges) for chunk in q.split(8192)]).cpu().numpy()[:,:2]
            if device.type=='cuda':torch.cuda.synchronize()
            inference.setdefault(name,[]).append(time.perf_counter()-start)
        masks=dict(full=common,near_body=common&(abs(xy[:,0])<.8)&(abs(xy[:,1]-.25*np.sin(4*t))<.4),wake=common&(xy[:,0]>=.8)&(xy[:,0]<3)&(abs(xy[:,1])<.6))
        for name,pred in preds.items():
            for region,mask in masks.items():add(name,region,pred,fields[frame,:,:2],mask,frame)
        if frame==manifest['figure_frame']:picture=dict(xy=xy,mask=common,truth=fields[frame,:,:2],**preds)
        if (index+1)%20==0:print('Evaluated',index+1,'/',len(frames),flush=True)
    result=[]
    for (name,region),(s,e,n,rr) in metrics.items():
        for j,c in enumerate('uv'):
            result.append(dict(method=name,region=region,component=c,points=n,rmse=float(np.sqrt(s[j]/n)),relative_l2_percent=float(100*np.sqrt(s[j]/e[j])),mean_snapshot_rRMSE_percent=float(np.mean(rr,axis=0)[j])))
    table(out/'metrics.csv',result);table(out/'frame_metrics.csv',perframe)
    np.savez_compressed(out/'comparison_frame.npz',**picture,frame=manifest['figure_frame'],time=times[manifest['figure_frame']])
    js(out/'inference.json',{name:dict(median_seconds=float(np.median(v)),frames=len(v),nodes=len(xy),chunk=8192) for name,v in inference.items()})
    js(out/'evaluation_protocol.json',dict(common_hull_nodes=int(common.sum()),prepared_fluid_nodes=len(xy),coverage=float(common.mean()),withheld_frames=len(frames),pressure_reference_available=False,pressure_gauge='p(6,1.5,t)=0 soft constraint; no reference pressure alignment metric',rRMSE='snapshot relative RMS equals snapshot relative L2; both global ratio and arithmetic snapshot mean reported'))
    diagnostics(out,models,manifest,device)
    for p,h in locks.items():assert sha(out/p)==h
    js(out/'final_checks.json',dict(complete=True,checkpoints_unchanged=True,withheld_fields_excluded_from_selection=True))
    plot(out)

def diagnostics(out,models,manifest,device):
    edges=manifest['segment_edges'];result={}
    for name,nets in models.items():
        rng=np.random.default_rng(8802)
        q=torch.tensor(np.column_stack([rng.uniform(-1.5,6,4096),rng.uniform(-1.5,1.5,4096),rng.uniform(edges[0],edges[-1],4096)]),dtype=torch.float32,device=device)
        q=q[fluid(q,.01)];ids=routes(q[:,2],edges) if len(nets)>1 else torch.zeros(len(q),dtype=torch.long,device=device)
        rr=[]
        for j,net in enumerate(nets):
            for chunk in q[ids==j].split(128):rr.append(residual(net,chunk.clone()).detach())
        r=torch.cat(rr);t=torch.linspace(edges[0],edges[-1],4096,device=device);theta=torch.arange(4096,device=device)*2*torch.pi/127
        wq,wy=surface(t,theta);wall=predict(nets,wq,edges)[:,:2]-wy
        result[name]=dict(residual_rms_c_mx_my=r.square().mean(0).sqrt().cpu().tolist(),wall_rmse_uv=wall.square().mean(0).sqrt().cpu().tolist())
    # Exact interface predictions and adjacent withheld timestamps, reported separately.
    q=torch.tensor(np.column_stack([np.linspace(-1.5,6,4096),rng.uniform(-1.5,1.5,4096),np.full(4096,edges[1])]),dtype=torch.float32,device=device);q=q[fluid(q,.01)]
    with torch.no_grad():jump=models['M2'][1](q)-models['M2'][0](q)
    result['interface']=dict(time=edges[1],uvp_jump_rms=jump.square().mean(0).sqrt().cpu().tolist(),ownership='right segment at shared interface, final endpoint included',pressure_jump='independent soft gauge; reported, not reference error')
    rows=list(csv.DictReader((out/'frame_metrics.csv').open()))
    result['adjacent_withheld_frames']=[r for r in rows if int(r['frame']) in [63,65] and r['region']=='full']
    js(out/'physics_and_interface.json',result)

def plot(out):
    z=np.load(out/'comparison_frame.npz');xy=z['xy'];mask=z['mask'];truth=z['truth'][:,1]
    tri=mtri.Triangulation(*xy.T)
    centers=xy[tri.triangles].mean(1)
    swept=(centers[:,0]/.52)**2+(np.maximum(abs(centers[:,1])-.25,0)/.0825)**2<=1
    tri.set_mask(~mask[tri.triangles].all(1)|swept)
    fig,axes=plt.subplots(2,3,figsize=(14,6),layout='constrained');lim=float(np.max(abs(truth[mask])))
    values=[truth,z['M0'][:,1],z['M2'][:,1],z['interpolation'][:,1]-truth,z['M0'][:,1]-truth,z['M2'][:,1]-truth]
    errorlim=max(float(np.quantile(abs(a[mask]),.99)) for a in values[3:])
    for ax,value,title,limit in zip(axes.flat,values,['CFD v','M0 v','M2 TD+TL v','Interpolation minus CFD','M0 minus CFD','M2 minus CFD'],[lim]*3+[errorlim]*3):
        im=ax.tripcolor(tri,value,shading='gouraud',cmap='RdBu_r',vmin=-limit,vmax=limit,rasterized=True);ax.set(title=title,xlim=(-1.5,6),ylim=(-1.5,1.5),aspect='equal',xlabel='x/c',ylabel='y/c')
        fig.colorbar(im,ax=ax)
    fig.suptitle(f"Withheld frame {int(z['frame'])}, t={float(z['time']):.4f}; common scales within each row")
    fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for name in ['M0','M2']:
        rows=list(csv.DictReader((out/(name+'_losses.csv')).open()));steps=[int(r['total_update']) for r in rows]
        ax[0].semilogy(steps,[float(r['total']) for r in rows],label=name);ax[1].semilogy(steps,[float(r['bulk']) for r in rows],label=name)
    for a,title in zip(ax,['Stochastic training objective','Observed bulk velocity loss']):a.set(xlabel='Total optimizer updates',ylabel='Loss',title=title);a.legend()
    fig.savefig(out/'loss_curves.png',dpi=160);plt.close(fig)

def main():
    global DATA,ARCHIVE
    p=argparse.ArgumentParser();p.add_argument('command',choices=['run','evaluate','smoke']);p.add_argument('--out',type=Path,default=HERE/'pilot');p.add_argument('--preset',choices=['pilot','paper','matched-full'],default='pilot');p.add_argument('--device',default='cpu');p.add_argument('--steps',type=int)
    p.add_argument('--data',type=Path,default=DATA);p.add_argument('--archive',type=Path,default=ARCHIVE)
    a=p.parse_args();torch.set_num_threads(4);device=torch.device(a.device)
    DATA=a.data;ARCHIVE=a.archive
    if a.command=='evaluate':evaluate(a.out,device);return
    a.out.mkdir(parents=True,exist_ok=False)
    total=a.steps or (1200 if a.preset=='pilot' else 1500000)
    assert total%6==0
    cfg=dict(seed=20261202,preset=a.preset,width=100,hidden_layers=10,activation='tanh',inputs=['x','y','t'],outputs=['u','v','p'],
        updates_per_network=dict(M0=total,M2=total if a.preset=='paper' else total//2),
        learning_rates=[.001,.0005,.0001],stages='equal thirds per network; Adam reset each segment',
        bulk_batch=256,physics_batch=64,wall_batch=64,inlet_batch=64,wall_weight=1.,fluid_weight=.01,gauge_weight=.01,solid_buffer=.01,
        log_every=100,checkpoint_selection='final weights only; no withheld validation',device=str(device),threads=4,
        python=platform.python_version(),torch=torch.__version__,numpy=np.__version__)
    js(a.out/'config.json',cfg);smoke(a.out,device)
    if a.command=='smoke':return
    manifest=prepare(a.out,cfg)
    print('Estimated pilot CPU fit seconds ~',2*total*json.loads((a.out/'smoke.json').read_text())['residual64_backward_seconds']*2,'plus evaluation; full preset should use Slurm',flush=True)
    train(a.out,cfg,manifest,device);evaluate(a.out,device)

if __name__=='__main__':main()
