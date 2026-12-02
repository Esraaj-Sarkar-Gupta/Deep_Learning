"""Eulerian moving-boundary PINN, with no sensor encoder or latent context."""
import torch
from torch import nn

class MBPINN(nn.Module):
    def __init__(self,bounds,width=100,layers=10):
        super().__init__()
        self.register_buffer('bounds',torch.tensor(bounds,dtype=torch.float32))
        modules=[]
        for i in range(layers):
            linear=nn.Linear(3 if i==0 else width,width)
            nn.init.xavier_normal_(linear.weight);nn.init.zeros_(linear.bias)
            modules.extend([linear,nn.Tanh()])
        linear=nn.Linear(width,3);nn.init.xavier_normal_(linear.weight);nn.init.zeros_(linear.bias)
        modules.append(linear);self.net=nn.Sequential(*modules)
    def forward(self,q):
        return self.net(2*(q-self.bounds[0])/(self.bounds[1]-self.bounds[0])-1)

def gradient(f,q):
    return torch.autograd.grad(f,q,torch.ones_like(f),create_graph=True,retain_graph=True)[0]

def residual(model,q,re=300.):
    q=q.requires_grad_(True)
    u,v,p=model(q).split(1,dim=1)
    gu,gv,gp=gradient(u,q),gradient(v,q),gradient(p,q)
    lapu=gradient(gu[:,0:1],q)[:,0:1]+gradient(gu[:,1:2],q)[:,1:2]
    lapv=gradient(gv[:,0:1],q)[:,0:1]+gradient(gv[:,1:2],q)[:,1:2]
    # +grad(p) follows the governing equation, correcting printed Eqs 11–12.
    return torch.cat([gu[:,0:1]+gv[:,1:2],
        gu[:,2:3]+u*gu[:,0:1]+v*gu[:,1:2]+gp[:,0:1]-lapu/re,
        gv[:,2:3]+u*gv[:,0:1]+v*gv[:,1:2]+gp[:,1:2]-lapv/re],1)

def surface(t,theta):
    q=torch.stack([.5*theta.cos(),.0625*theta.sin()+.25*(4*t).sin(),t],1)
    uv=torch.stack([torch.zeros_like(t),(4*t).cos()],1)
    return q,uv

def fluid(q,buffer=0.):
    return (q[:,0]/(.5+buffer))**2+((q[:,1]-.25*(4*q[:,2]).sin())/(.0625+buffer))**2>1

def routes(t,edge):
    # Internal interface belongs to the later segment; final endpoint is closed.
    return torch.bucketize(t,torch.as_tensor(edge[1:-1],device=t.device,dtype=t.dtype),right=True)

@torch.no_grad()
def predict(models,q,edges):
    if len(models)==1:return models[0](q)
    ids=routes(q[:,2],edges);value=q.new_empty((len(q),3))
    for j,model in enumerate(models):
        mask=ids==j
        if mask.any():value[mask]=model(q[mask])
    return value
