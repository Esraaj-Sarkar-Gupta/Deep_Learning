"""Illustrate the prescribed moving gate, without CFD values or error selection."""
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from model import gate
from run import HERE

def main():
    x,y=np.meshgrid(np.linspace(-1.5,6,260),np.linspace(-1.5,1.5,130));theta=np.linspace(0,2*np.pi,150)
    fig,axs=plt.subplots(2,2,figsize=(12,6),layout='constrained')
    for phase,ax in zip([0,np.pi/2,np.pi,3*np.pi/2],axs.flat):
        t=phase/4;yb=.25*np.sin(phase)
        q=torch.tensor(np.column_stack([x.ravel(),y.ravel(),np.full(x.size,t)]),dtype=torch.float64)
        g=gate(q).reshape(x.shape).numpy()
        im=ax.pcolormesh(x,y,g,cmap='viridis',vmin=0,vmax=1,shading='auto')
        ax.contour(x,y,g,levels=[.001,.5,.999],colors='white',linewidths=.6)
        ax.fill(.5*np.cos(theta),yb+.0625*np.sin(theta),color='black')
        ax.add_patch(Rectangle((-.8,yb-.4),1.6,.8,fill=False,edgecolor='red',lw=1.2))
        ax.set(aspect='equal',title=f'phase {phase/np.pi:.1f} pi; red = near-body scoring region',xlabel='x/c',ylabel='y/c')
    fig.colorbar(im,ax=axs.ravel().tolist(),label='direct correction gate')
    fig.savefig(HERE/'gate_geometry.png',dpi=170);plt.close(fig)

if __name__=='__main__':main()
