"""Compact-support, body-relative velocity correction; no PINN assumptions."""
from dataclasses import dataclass, asdict
import math
import torch
from torch import nn

PERIOD = math.pi / 2
REGIONS = {'trailing_edge': (.25, .80, .30),
           'near_wake': (.80, 2.50, .60), 'downstream': (2.50, 6., .75)}


def body_y(t):
    return .25 * torch.sin(4 * t)


def trailing_edge(t):
    return torch.stack((torch.full_like(t, .5), body_y(t)), -1)


def smoothstep(z):
    z = z.clamp(0, 1)
    return z**3 * (10 + z * (-15 + 6*z))


@dataclass(frozen=True)
class Gate:
    left: float = .25
    right: float = .80
    height: float = .30
    taper: float = .10
    moving: bool = True

    def coordinates(self, xy, t):
        x = xy[..., 0]
        y = xy[..., 1] - (body_y(t) if self.moving else 0)
        return x, y

    def __call__(self, xy, t):
        x, y = self.coordinates(xy, t)
        # Product of C2 tapers. Exact zero outside the expanded rectangle.
        return (smoothstep((x-self.left+self.taper)/self.taper)
                * smoothstep((self.right+self.taper-x)/self.taper)
                * smoothstep((self.height+self.taper-y.abs())/self.taper))

    def regions(self, xy, t):
        x, y = self.coordinates(xy, t)
        core = (x >= self.left) & (x <= self.right) & (y.abs() <= self.height)
        weight = self(xy, t)
        return core, (weight > 0) & ~core


class Correction(nn.Module):
    def __init__(self, gate=Gate(), width=32):
        super().__init__()
        self.gate = gate
        self.net = nn.Sequential(nn.Linear(4, width), nn.Tanh(),
                                 nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, xy, t):
        x, y = self.gate.coordinates(xy, t)
        features = torch.stack(((x-.5)/.5, y/.3, torch.sin(4*t), torch.cos(4*t)), -1)
        return self.gate(xy, t)[..., None] * self.net(features)


def corrected(base_velocity, correction, xy, t):
    delta = correction(xy, t)
    # Explicit selection protects exact identity even after training.
    return torch.where((correction.gate(xy, t) > 0)[..., None], base_velocity+delta, base_velocity)


def smoke():
    torch.manual_seed(20261202)
    model = Correction().double()
    xy = torch.tensor([[.5, 0.], [.65, .1], [2., 0.], [-1., 0.]], dtype=torch.float64)
    t = torch.tensor([0., .1, .2, .3], dtype=torch.float64)
    base = torch.randn(4, 2, dtype=torch.float64)
    assert torch.equal(model(xy, t), torch.zeros_like(base))
    assert torch.equal(corrected(base, model, xy, t), base)
    opt = torch.optim.Adam(model.parameters(), lr=.01)
    for _ in range(3):
        opt.zero_grad()
        (model(xy, t)[:2]-1).square().mean().backward()
        opt.step()
    assert model(xy, t)[:2].abs().max() > 0
    assert torch.equal(corrected(base, model, xy, t)[2:], base[2:])
    # C2 gate joins and differentiable phase/body coordinates.
    bounds = torch.tensor([[.15, 0.], [.9, 0.], [.5, .4]], dtype=torch.float64, requires_grad=True)
    weights = model.gate(bounds, torch.zeros(3, dtype=torch.float64))
    assert weights.abs().max() < 1e-12
    first = torch.autograd.grad(weights.sum(), bounds, create_graph=True)[0]
    second = torch.autograd.grad(first.sum(), bounds)[0]
    assert first.abs().max() < 1e-10 and second.abs().max() < 1e-9
    # Geometry and region classification at opposite plunge extrema.
    times = torch.tensor([math.pi/8, 3*math.pi/8], dtype=torch.float64)
    assert torch.allclose(trailing_edge(times), torch.tensor([[.5,.25],[.5,-.25]], dtype=torch.float64))
    core, blend = model.gate.regions(xy, t)
    assert core[:2].all() and not core[2:].any() and not blend[2:].any()
    return dict(zero_initial_delta=0., outside_delta_after_updates=0.,
                c2_first_derivative_max=float(first.detach().abs().max()),
                c2_second_derivative_max=float(second.abs().max()), status='passed')


if __name__ == '__main__':
    import json
    print(json.dumps(smoke(), indent=2))
