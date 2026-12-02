"""One-frame permutation-invariant noisy-sensor encoder and coordinate decoder."""
import torch
from torch import nn


class Pooled(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer('mean',torch.as_tensor(mean,dtype=torch.float32))
        self.register_buffer('scale',torch.as_tensor(scale,dtype=torch.float32))
        self.tokens=nn.Sequential(nn.Linear(4,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh())
        self.decoder=nn.Sequential(nn.Linear(20,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,2))

    def encode(self, xy, velocity):
        # Fixed chord-unit coordinate scaling; no field-derived spatial features.
        coords=xy/xy.new_tensor([6.,1.5])
        return self.tokens(torch.cat((coords,(velocity-self.mean)/self.scale),-1)).mean(-2)

    def decode(self, xy, phase, latent):
        coords=xy/xy.new_tensor([6.,1.5])
        features=torch.cat((coords,torch.sin(phase)[...,None],torch.cos(phase)[...,None],latent),-1)
        return self.mean+self.scale*self.decoder(features)

    def forward(self, xy, velocity, query, phase):
        latent=self.encode(xy,velocity)
        return self.decode(query,phase[:,None].expand(query.shape[:2]),
                           latent[:,None].expand(-1,query.shape[1],-1))


def smoke():
    torch.manual_seed(991)
    model=Pooled([1.,0.],[.3,.4])
    xy=torch.randn(2,64,2); values=torch.randn(2,64,2)
    visible=torch.arange(48); hidden=torch.arange(48,64)
    phase=torch.tensor([.2,1.7]); order=torch.randperm(48)
    a=model(xy[:,visible],values[:,visible],xy[:,hidden],phase)
    b=model(xy[:,visible][:,order],values[:,visible][:,order],xy[:,hidden],phase)
    permutation_delta=float((a-b).detach().abs().max())
    assert torch.allclose(a,b,atol=1e-6,rtol=1e-6)
    changed=values.clone(); changed[:,hidden]+=10000
    c=model(xy[:,visible],changed[:,visible],xy[:,hidden],phase)
    assert torch.equal(a,c)
    a.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
    return dict(permutation_max_delta=permutation_delta,hidden_target_mutation_delta=0.,
                parameter_count=sum(p.numel() for p in model.parameters()),status='passed')


if __name__=='__main__':
    import json
    print(json.dumps(smoke(),indent=2))
