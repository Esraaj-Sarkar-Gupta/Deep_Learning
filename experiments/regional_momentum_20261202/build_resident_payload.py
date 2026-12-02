"""HPC-only: construct payload from data already resident; no CFD upload."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);a=p.parse_args()
here=Path(__file__).resolve().parent;out=here/'payload';out.mkdir(exist_ok=False)
info=json.loads((here/'metadata/protocol.json').read_text());manifest=json.loads((here/'metadata/paper_manifest.json').read_text())
with np.load(a.data) as z:
    xy=z['xy'];times=z['times'];fields=z['fields']
assert hashlib.sha256(np.ascontiguousarray(xy)).hexdigest()=='ee2253200627083b4b29107757a0165ed42c6ac120619ceb89bc96bc0c2128ef'
assert hashlib.sha256(np.ascontiguousarray(fields)).hexdigest()=='800ee807856c5491a843a090bf01a55e5a436bc7697a109e7cda42595ce4374f'
ux=np.unique(xy[:,0]);uy=np.unique(xy[:,1]);ids=np.flatnonzero((np.searchsorted(ux,xy[:,0])%4==0)&(np.searchsorted(uy,xy[:,1])%4==0))
inlet=ids[xy[ids,0]==xy[ids,0].min()];observed=np.array(manifest['observed_frames'])
np.savez_compressed(out/'observations.npz',xy=xy[ids],velocity=fields[observed][:,ids,:2],times=times[observed],inlet_local=np.flatnonzero(np.isin(ids,inlet)))
frames=np.array(info['validation_frames']);ids=np.array(info['point_ids']);actual=times[frames];query=np.array(info['query_times'])
np.savez_compressed(out/'validation.npz',xy=xy[ids],truth=fields[frames][:,ids,:2],actual_times=actual,query_times=query,point_ids=ids,frames=frames)
for name,value in [('paper_manifest.json',manifest),('protocol.json',info)]:
    (out/name).write_text(json.dumps(value,indent=2)+'\n')
print('Built payload from resident data:',a.data)
