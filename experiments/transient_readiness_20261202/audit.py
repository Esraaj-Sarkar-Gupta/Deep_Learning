"""Read-only source audit; writes only beside this script. No training."""
from pathlib import Path
import io, json, zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SEED = 20261202

def inspect(label, path, period, probes):
    with np.load(ROOT / path) as z:
        xy, t = z['xy'], z['times'].astype(float)
        fields = z['fields']
        ids = np.random.default_rng(SEED).choice(len(xy), min(4096,len(xy)), replace=False)
        a = fields[:,ids,:2].astype(float)
        pids = [int(np.argmin(((xy-p)**2).sum(1))) for p in probes]
        probe = fields[:,pids,1].copy()
        shapes = {k:list(z[k].shape) for k in z.files}
    # One-period recurrence with linear interpolation in time. This is a
    # retrospective descriptive check, never a model/test selection score.
    valid = t >= t[0]+period
    shifted = t[valid]-period
    hi = np.searchsorted(t,shifted).clip(1,len(t)-1)
    w = ((shifted-t[hi-1])/(t[hi]-t[hi-1]))[:,None,None]
    pred = a[hi-1]*(1-w)+a[hi]*w
    truth = a[valid]
    err = pred-truth
    info = dict(path=path, bytes=(ROOT/path).stat().st_size, shapes=shapes,
                time=[float(t[0]),float(t[-1])], dt_median=float(np.median(np.diff(t))),
                coordinate_bounds=[xy.min(0).tolist(),xy.max(0).tolist()],
                period=period, sampled_nodes=len(ids), sample_seed=SEED,
                recurrence_frames=int(valid.sum()),
                recurrence_rmse=np.sqrt(np.mean(err**2,axis=(0,1))).tolist(),
                recurrence_relative_l2_percent=(100*np.sqrt((err**2).sum((0,1))/(truth**2).sum((0,1)))).tolist(),
                probe_coordinates=xy[pids].tolist())
    return info,t,probe

def main():
    c,ct,cp=inspect('cylinder','Data/prepared/cylinder_crop.npz',6.066398974870424,[[1,0],[4,0]])
    a,at,ap=inspect('airfoil','PINN/runs/airfoil_local/prepared.npz',np.pi/2,[[.57,0],[1.5,0]])
    cf=np.loadtxt(ROOT/'Data/Re100_fixe00.reactions',usecols=(0,1,2,3))
    with zipfile.ZipFile(ROOT/'300_1pt0.zip') as z:
        af=np.loadtxt(io.BytesIO(z.read('300_1pt0/force_data.txt')))
        original=[n for n in z.namelist() if '/Spatial_files/AllinOne' in n and n.endswith('.dat')]
        converted=[n for n in z.namelist() if '/Spatial_files_with_body/AllinOne' in n and n.endswith('.dat')]
    fig,ax=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for row,(name,f,t,p,window) in enumerate([('Cylinder',cf,ct,cp,c['time']),('Airfoil',af,at,ap,a['time'])]):
        # Reported force columns: units/coefficient normalization unverified.
        ax[row,0].plot(f[:,0],f[:,2],lw=.7,color='tab:blue')
        ax[row,0].axvspan(*window,color='tab:orange',alpha=.4,label='dense velocity window')
        ax[row,0].set(xlabel='Reported time',ylabel='Reported transverse force',title=name+': load history (symlog scale)',yscale='symlog')
        ax[row,0].legend(fontsize=8)
        for j in range(2): ax[row,1].plot(t,p[:,j],label=f'probe {j+1}')
        ax[row,1].set(xlabel='Reported time',ylabel='v (stored units)',title=name+': available dense window')
        ax[row,1].legend(fontsize=8)
    fig.savefig(OUT/'availability.png',dpi=180)
    plt.close(fig)
    result=dict(seed=SEED,cylinder=c,airfoil=a,
                force_histories={'cylinder':{'rows':len(cf),'time':cf[[0,-1],0].tolist()},'airfoil':{'rows':len(af),'time':af[[0,-1],0].tolist()}},
                airfoil_archive={'original_fields':len(original),'body_augmented_copies':len(converted)},
                interpretation='Startup loads exist but startup dense fields were not found. Available fields are late periodic windows; recurrence is descriptive and does not prove exact periodicity.')
    (OUT/'audit_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
