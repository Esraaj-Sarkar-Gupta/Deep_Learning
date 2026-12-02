"""Freeze geometry-selected cycle-three validation without inspecting test errors."""
from pathlib import Path
import sys,json,shutil
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];PAPER=HERE.parent/'mbpinn_paper_20261202'
sys.path.insert(0,str(PAPER))
from experiment import geometry,sha

out=HERE/'payload';out.mkdir(exist_ok=False)
shutil.copyfile(PAPER/'pilot/observations.npz',out/'observations.npz')
shutil.copyfile(PAPER/'pilot/manifest.json',out/'paper_manifest.json')
with np.load(ROOT/'PINN/runs/airfoil_local/prepared.npz') as z:xy=z['xy'];times=z['times']
obs=dict(np.load(out/'observations.npz'));_,_,common=geometry(obs['xy'],xy)
protocol=json.loads((ROOT/'PINN/runs/airfoil_local/later_cycle/protocol.json').read_text())
sensors=np.array(protocol['sensors'])
# Frame 128 closes the last observed bulk interval and also starts cycle three.
# It cannot be a validation timestamp for this observation task.
observed_frames=np.array(json.loads((out/'paper_manifest.json').read_text())['observed_frames'])
frames=np.setdiff1d(np.array(protocol['groups']['validation']['indices']),observed_frames)
assert not np.intersect1d(frames,observed_frames).size
pool=np.flatnonzero(common&~np.isin(np.arange(len(xy)),sensors))
ids=np.sort(np.random.default_rng(99107).choice(pool,8192,replace=False))
actual=times[frames];query=np.stack([actual-2*np.pi/2,actual-np.pi/2])
edge=np.array(json.loads((out/'paper_manifest.json').read_text())['segment_edges'])
assert (query[0]>=edge[0]).all() and (query[0]<edge[1]).all()
assert (query[1]>=edge[1]).all() and (query[1]<=edge[2]).all()
assert np.allclose(np.sin(4*query),np.sin(4*actual)[None],atol=1e-12)
with np.load(ROOT/'PINN/runs/airfoil_local/prepared.npz') as z:truth=z['fields'][frames][:,ids,:2]
np.savez_compressed(out/'validation.npz',xy=xy[ids],truth=truth,actual_times=actual,query_times=query,point_ids=ids,frames=frames)
info=dict(validation_frames=frames.tolist(),point_ids=ids.tolist(),point_seed=99107,query_times=query.tolist(),actual_times=actual.tolist(),
    reconstruction='cycle-three same-case phase-folded validation; not extrapolation or independent trajectories',
    dependency='cycles are highly periodic, and the 124 final frames were previously inspected; final ablation is a reserved same-case comparison, not an untouched test',
    unavailable_validation='no unreserved intermediate CFD timestamps exist inside the fitted interval',
    observations_sha256=sha(out/'observations.npz'),validation_sha256=sha(out/'validation.npz'),
    region_definitions=dict(upstream='x<-.8',near_body='abs(x)<.8 and abs(y-.25*sin(4t))<.4',wake='x>=.8 and abs(y)<=.6',other='remaining common fluid points'),
    weighted_momentum='raw 1+3*g(x,y); smooth ramp x=.5 to .8; |y|=.6 to .9; divide by batch mean',
    blend_rule='only if interpolation wins both u and v upstream on at least 80% of validation frame/view pairs and both aggregate RMSEs; fixed quintic gate 1 at x<=-1.2, 0 at x>=-.8, no fitted amplitudes',
    holdout='reserved 124 original paper withheld frames accessed only after variant and blend are locked')
(out/'protocol.json').write_text(json.dumps(info,indent=2)+'\n')
print('Payload frozen:',len(frames),'actual frames,',len(ids),'points, 2 phase-equivalent segment views')
