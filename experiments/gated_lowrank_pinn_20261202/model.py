"""Fresh differentiable low-rank u,v residual; no dense encoder/POD weights."""
import math
import torch
from torch import nn
from paper_model import MBPINN

def smooth(z):
    z=z.clamp(0,1)
    return z**3*(10-15*z+6*z*z)

def gate(q):
    # c=1, trailing edge x=.5; x ramp begins .3c behind the trailing edge.
    eta=q[:,1]-.25*torch.sin(4*q[:,2])
    return smooth((q[:,0]-.8)/.4)*(1-smooth((eta.abs()-.6)/.3))

class GatedPINN(nn.Module):
    def __init__(self,bounds,rank=16):
        super().__init__()
        self.base=MBPINN(bounds);self.rank=rank
        # Preserve the baseline RNG stream: adding a decoder cannot change the
        # random initialization of later base networks.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(71291)
            self.spatial=nn.Sequential(nn.Linear(2,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,2*rank))
            self.temporal=nn.Sequential(nn.Linear(3,32),nn.Tanh(),nn.Linear(32,rank))
            for net in (self.spatial,self.temporal):
                for m in net:
                    if isinstance(m,nn.Linear):nn.init.xavier_normal_(m.weight);nn.init.zeros_(m.bias)
            nn.init.zeros_(self.temporal[-1].weight);nn.init.zeros_(self.temporal[-1].bias)

    @property
    def bounds(self):return self.base.bounds

    def correction(self,q):
        # Normalization and body motion remain inside the derivative graph.
        eta=q[:,1]-.25*torch.sin(4*q[:,2])
        space=torch.stack([2*(q[:,0]+1.5)/7.5-1,eta/1.5],1)
        tau=2*(q[:,2]-self.bounds[0,2])/(self.bounds[1,2]-self.bounds[0,2])-1
        phase=4*q[:,2]
        modes=self.spatial(space).reshape(-1,self.rank,2)
        coeff=self.temporal(torch.stack([tau,phase.sin(),phase.cos()],1))
        return gate(q)[:,None]*(modes*coeff[:,:,None]).sum(1)/math.sqrt(self.rank)

    def forward(self,q):
        base=self.base(q)
        return torch.cat([base[:,:2]+self.correction(q),base[:,2:3]],1)

def build(label,bounds):return MBPINN(bounds) if label=='uniform' else GatedPINN(bounds)
