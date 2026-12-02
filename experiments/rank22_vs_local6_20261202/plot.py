"""Publication-independent figure for the saved, frozen model comparison."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent/'results'
with (out/'accuracy.csv').open() as f: rows=list(csv.DictReader(f))
regions=['full_field','trailing_edge','blend_zone','near_wake','downstream']
methods={'global16':'Global 16','global22':'Global 22','local16_plus6':'Global 16 + local 6'}
fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
for ax,c in zip(axes,'uv'):
    for j,(method,label) in enumerate(methods.items()):
        values=[next(float(r['relative_l2_pct']) for r in rows if r['method']==method and r['region']==region and r['component']==c) for region in regions]
        ax.bar(np.arange(len(regions))+(j-1)*.25,values,width=.25,label=label)
    ax.set_xticks(np.arange(len(regions)),['Full field','Trailing edge','Blend zone','Near wake','Downstream'],rotation=20,ha='right')
    ax.set(title=f'{c}: cycle-four nonsensor errors',ylabel='Relative L2 error (%)')
    ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
axes[0].legend(fontsize=8)
fig.savefig(out/'regional_errors.png',dpi=180)
plt.close(fig)
