"""Frozen geometry-only regions and compact, smooth loss/blending gates."""
import numpy as np
import torch

def masks(xy,t):
    x=xy[:,0];y=xy[:,1];yb=.25*np.sin(4*t)
    upstream=x<-.8
    near=(abs(x)<.8)&(abs(y-yb)<.4)
    wake=(x>=.8)&(abs(y)<=.6)
    return dict(full=np.ones(len(x),bool),upstream=upstream,near_body=near,wake=wake,
                other=~(upstream|near|wake))

def smooth(z):
    z=z.clamp(0,1)
    return z**3*(10-15*z+6*z*z)

def wake_gate(q):
    # Wake follows the known mean plunge path; envelope contains h=.25.
    return smooth((q[:,0]-.5)/.3)*(1-smooth((q[:,1].abs()-.6)/.3))

def momentum_weights(q,strength=3.):
    w=1+strength*wake_gate(q)
    return w/w.mean()

def upstream_gate(xy):
    x=np.clip((-.8-xy[:,0])/.4,0,1)
    return x**3*(10-15*x+6*x*x)
