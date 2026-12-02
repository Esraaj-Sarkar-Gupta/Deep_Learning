"""Score a fixed, untuned gate blend after the specialist checkpoint is locked."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import Gate,Correction
from run import Encoder,split_cycles,evaluate,digest,write_json,write_csv


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--encoder',type=Path,required=True)
    p.add_argument('--pilot',type=Path,required=True)
    a=p.parse_args()
    checkpoint=a.pilot/'specialist.pt'
    provenance=json.loads((a.pilot/'provenance.json').read_text())
    assert digest(checkpoint)==provenance['checkpoint_before_test_sha256']
    with np.load(a.data,allow_pickle=False) as z: data={k:z[k] for k in z.files}
    state=torch.load(a.encoder,map_location='cpu',weights_only=False)
    assert digest(a.encoder)==provenance['base_sha256']
    selected=torch.load(checkpoint,map_location='cpu',weights_only=False)
    gate=Gate(**selected['metadata']['gate'])
    model=Correction(gate); model.load_state_dict(selected['correction']); model.eval()
    base=Encoder(state,len(data['xy'])); sensors=state['sensors'].numpy()
    with torch.no_grad(): coeff=base.coefficients(torch.from_numpy(data['fields'][:,sensors]))
    held=np.flatnonzero(~np.isin(np.arange(len(data['xy'])),sensors))
    test=split_cycles(data['times'])[0][3]
    write_json(a.pilot/'blend_specification.json',dict(
        rule='base + g*(linear_sensor_interpolation-base)',gate=gate.__dict__,
        out_of_hull='nearest sensor',same_frame_sensors=64,parameters_retuned=False,
        description='New fixed comparator, not Chat A segmented-PINN blend; reuses specialist cycle-three-selected gate'))
    rows,probes=evaluate(base,coeff,data,held,test,gate,model,a.pilot,'comparison',sensors)
    troughs=[]
    methods=list(dict.fromkeys(r['method'] for r in probes))
    fig,axes=plt.subplots(3,1,figsize=(10,9),layout='constrained')
    for ax,probe in zip(axes,['trailing_edge','near_wake','downstream']):
        truth=[r for r in probes if r['probe']==probe and r['method']=='base']
        ax.plot([r['time'] for r in truth],[r['truth_v'] for r in truth],color='black',label='CFD truth')
        for method in methods:
            trace=[r for r in probes if r['probe']==probe and r['method']==method]
            ax.plot([r['time'] for r in trace],[r['v'] for r in trace],label=method,
                    linestyle='--' if method=='specialist' else '-',linewidth=1)
            if probe=='trailing_edge':
                true=min(trace,key=lambda r:r['truth_v']); pred=min(trace,key=lambda r:r['v'])
                troughs.append(dict(method=method,truth_min=true['truth_v'],
                    prediction_at_truth_min=true['v'],predicted_min=pred['v'],
                    signed_trough_error=pred['v']-true['truth_v'],
                    truth_min_time=true['time'],predicted_min_time=pred['time']))
        ax.set(title=probe,ylabel='v (lab frame)'); ax.grid(alpha=.2)
    axes[0].legend(fontsize=7,ncol=2); axes[-1].set_xlabel('Simulation time; cycle four')
    fig.savefig(a.pilot/'cycle4_probe_comparison.png',dpi=160); plt.close(fig)
    write_csv(a.pilot/'comparison_trough.csv',troughs)
    assert digest(checkpoint)==provenance['checkpoint_before_test_sha256']
    print('fixed comparison completed',flush=True)


if __name__=='__main__': main()
