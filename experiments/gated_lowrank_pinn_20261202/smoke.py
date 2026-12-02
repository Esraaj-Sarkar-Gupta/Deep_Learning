"""Gate chain rule, physical derivatives, zero initialization, TD+TL and reload."""
import copy,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from model import GatedPINN,gate
from paper_model import MBPINN,residual,routes,fluid
from train import make_batch,objective,js
from run import HERE,PAYLOAD

class Manufactured(nn.Module):
    def forward(self,q):
        x,y,t=q.unbind(1);g=gate(q)
        return torch.stack([x*x+.3*t+g*(x*y+t),y*y-.2*t+g*(x*x-y*t),x*y+.1*t],1)

def manufactured_check(model=None):
    # Independent finite differences of the COMPLETE field in raw x,y,t.
    q=torch.tensor([[.97,.83,0.13],[1.5,.76,.21],[.4,.3,.12],[1.1,-.61,.2]],dtype=torch.float64)
    m=Manufactured() if model is None else model
    # Actual model checks use in-interval physical times and a vertical gate ramp.
    if model is not None:
        q[:,2]+=float(model.bounds[0,2])
    auto=residual(m,q.clone()).detach().numpy();a=q.numpy()
    def f(a):return m(torch.tensor(a,dtype=torch.float64)).detach().numpy()
    value=f(a);first=[];second=[];h=2e-5;h2=2e-4
    for axis in range(3):
        d=np.zeros_like(a);d[:,axis]=h;first.append((f(a+d)-f(a-d))/(2*h))
        d[:,axis]=h2;second.append((f(a+d)-2*value+f(a-d))/(h2*h2))
    dx,dy,dt=first;xx,yy,_=second;u,v=value[:,:2].T
    fd=np.column_stack([dx[:,0]+dy[:,1],dt[:,0]+u*dx[:,0]+v*dy[:,0]+dx[:,2]-(xx[:,0]+yy[:,0])/300,
                       dt[:,1]+u*dx[:,1]+v*dy[:,1]+dy[:,2]-(xx[:,1]+yy[:,1])/300])
    error=float(abs(auto-fd).max());assert np.allclose(auto,fd,atol=2e-5,rtol=2e-5),(auto,fd)
    z=q.clone().requires_grad_();gt=torch.autograd.grad(gate(z).sum(),z)[0][:,2]
    assert gt.abs().max()>.1 # Catches detaching moving-body gate/time inputs.
    return error,gt.tolist()

def main():
    torch.set_num_threads(4);torch.manual_seed(20261202)
    obs=dict(np.load(PAYLOAD/'observations.npz'));manifest=json.loads((PAYLOAD/'paper_manifest.json').read_text())
    edges=manifest['segment_edges'];bounds=[[-1.5,-1.5,edges[0]],[6,1.5,edges[1]]]
    initial=torch.random.get_rng_state();m=GatedPINN(bounds);torch.random.set_rng_state(initial);b=MBPINN(bounds)
    assert all(torch.equal(p,q) for p,q in zip(m.base.parameters(),b.parameters()))
    batch=make_batch(obs,manifest,edges[:2],np.random.default_rng(20261202),{})
    assert fluid(torch.tensor(batch[6]),.01).all()
    q=torch.tensor(np.column_stack([np.linspace(-1.5,6,1024),np.linspace(-1.5,1.5,1024),np.linspace(*edges[:2],1024)]),dtype=torch.float32)
    assert torch.equal(m(q),b(q));assert torch.count_nonzero(m.correction(q))==0
    # Loss AND base gradients match at zero correction, despite new trainable head.
    ts=lambda:[torch.tensor(x) for x in batch]
    loss,_=objective(m,ts(),0.);loss.backward();lb,_=objective(b,ts(),0.);lb.backward()
    assert torch.allclose(loss,lb,atol=1e-7,rtol=1e-6)
    gd=max(float((p.grad-r.grad).abs().max()) for p,r in zip(m.base.parameters(),b.parameters()))
    assert gd<2e-5
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert m.temporal[-1].weight.grad.abs().max()>0
    # Nonzero learned residual must remain exactly zero outside support.
    opt=torch.optim.Adam(m.parameters(),lr=.001);opt.step()
    correction=m.correction(q);outside=gate(q)==0
    assert correction.abs().max()>0 and torch.count_nonzero(correction[outside])==0
    assert torch.equal(m(q)[outside],m.base(q)[outside])
    loss,_=objective(m,ts(),0.);opt.zero_grad();loss.backward()
    assert m.spatial[0].weight.grad.abs().max()>0
    # Later network receives all learned parameters, but its own local time bounds.
    later=GatedPINN([[-1.5,-1.5,edges[1]],[6,1.5,edges[2]]])
    for p,r in zip(later.parameters(),m.parameters()):p.data.copy_(r.data)
    assert all(torch.equal(p,r) for p,r in zip(later.parameters(),m.parameters()))
    assert later.bounds[0,2]!=m.bounds[0,2]
    assert routes(torch.tensor([edges[0],edges[1],edges[2]]),edges).tolist()==[0,1,1]
    target=HERE/'smoke_checkpoint.pt';torch.save(m.state_dict(),target);reload=GatedPINN(bounds);reload.load_state_dict(torch.load(target,weights_only=True));assert torch.equal(m(q),reload(q))
    # C2 flat boundaries: value/first/second spatial derivatives vanish at ramps.
    for x in [.8,1.2]:
        z=torch.tensor([[x,0.,0.]],dtype=torch.float64,requires_grad=True);g=gate(z)
        d=torch.autograd.grad(g.sum(),z,create_graph=True)[0]
        dd=torch.autograd.grad(d[:,0].sum(),z)[0]
        assert abs(float(d[:,0].detach()))<1e-10 and abs(float(dd[:,0]))<1e-9
    fd,gt=manufactured_check()
    actual_fd,_=manufactured_check(copy.deepcopy(m).double())
    start=time.perf_counter()
    for _ in range(10):
        loss,_=objective(m,ts(),0.);opt.zero_grad();loss.backward();opt.step()
    js(HERE/'smoke.json',dict(zero_initial_prediction_exact=True,zero_outside_after_update_exact=True,
        first_base_gradient_max_difference=gd,manufactured_residual_max_error=fd,
        actual_decoder_residual_fd_max_error=actual_fd,gate_time_derivatives=gt,
        gate_C2=True,finite_gradients=True,both_decoder_branches_learn=True,solid_exclusion=True,
        full_transfer=True,new_segment_bounds_preserved=True,endpoint_routes=[0,1,1],reload_exact=True,
        gated_seconds_per_step=(time.perf_counter()-start)/10,
        params_uniform=sum(p.numel() for p in b.parameters()),params_gated=sum(p.numel() for p in m.parameters())))
    print((HERE/'smoke.json').read_text())

if __name__=='__main__':main()
