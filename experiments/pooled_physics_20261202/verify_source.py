"""Training-frame metadata/finite-difference diagnostics, never fit targets."""
from pathlib import Path
import zipfile,io,json,hashlib
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
out=HERE/'results'
with zipfile.ZipFile(ROOT/'300_1pt0.zip') as z:
    names=['300_1pt0/convert_add_body_position.py','300_1pt0/plot_three_timestamps.py']
    evidence={n:hashlib.sha256(z.read(n)).hexdigest() for n in names}
    n='300_1pt0/Spatial_files/AllinOne181056.dat'
    a=np.loadtxt(io.BytesIO(z.read(n)),skiprows=1).reshape(583,895,5)
    t=181056*.0002;yb=.25*np.sin(4*t);velocity=np.cos(4*t)
    x=a[0,:,0];y=a[:,0,1]
    assert np.allclose(a[:,:,0],x[None,:]) and np.allclose(a[:,:,1],y[:,None])
    du=np.gradient(a[:,:,2],x,axis=1);dv=np.gradient(a[:,:,3],y,axis=0)
    level=(a[:,:,0]/.5)**2+((a[:,:,1]-yb)/.0625)**2
    fluid=(abs(a[:,:,0])<5)&(abs(a[:,:,1])<1.4)&(level>4)
    div=du[fluid]+dv[fluid]
    evidence.update(training_frame=n,time=t,body_center_y=yb,wall_velocity_v=velocity,
        raw_grid_shape=list(a.shape),finite_difference_fluid_points=int(fluid.sum()),
        training_fluid_divergence_rms=float(np.sqrt(np.mean(div**2))),
        training_fluid_divergence_abs_quantiles=np.quantile(abs(div),[.5,.9,.99]).tolist(),
        interpretation='Incompressibility is the common spatial constraint for the documented incompressible 2-D flow. Raw-field finite differences are a consistency diagnostic, not an exact solver residual or a dense fitting target. No viscosity/pressure assumptions are needed for divergence=0. No-slip wall condition and unsteady momentum are not enabled.')
    flat=a.reshape(-1,5);lev=level.ravel();stats={}
    for key,m in {'interior':lev<.9,'surface_band':abs(lev-1)<.03}.items():
        stats[key]=dict(points=int(m.sum()),rmse_to_rigid_velocity=np.sqrt(np.mean((flat[m,2:4]-[0,velocity])**2,axis=0)).tolist())
    evidence['wall_check']=stats
    evidence['wall_status']='Not verified: near-wall samples are not exact boundary nodes, so discrepancy cannot establish a boundary condition. Wall penalty disabled.'
    (out/'physics_verification.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps(evidence,indent=2))
