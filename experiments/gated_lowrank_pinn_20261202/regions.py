"""Geometry-only regional masks, including the exact output-gate transition."""
import numpy as np
def masks(xy,t):
    x,y=xy.T;eta=y-.25*np.sin(4*t)
    upstream=x<-.8;near=(abs(x)<.8)&(abs(eta)<.4);wake=(x>=.8)&(abs(y)<=.6)
    sx=np.clip((x-.8)/.4,0,1);sy=np.clip((abs(eta)-.6)/.3,0,1)
    sx=sx**3*(10-15*sx+6*sx*sx);sy=sy**3*(10-15*sy+6*sy*sy)
    g=sx*(1-sy)
    return dict(full=np.ones(len(x),bool),upstream=upstream,near_body=near,wake=wake,
                transition=(g>0)&(g<1),gate_core=g==1,other=~(upstream|near|wake))
