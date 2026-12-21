"""Normal-only predictive VAE with learned relaxation between observed events."""
import torch
from torch import nn
from torch.nn import functional as F
from .guarded import masked, nll


class Relaxation(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        self.kind = kind
        self.width = width
        self.project = nn.Linear(2 * width, 3 * width)

    def forward(self, inputs, gaps):
        state = torch.zeros_like(inputs[:, 0])
        states = []
        for observed, gap in zip(inputs.unbind(1), gaps.unbind(1)):
            a, b, c = self.project(torch.cat((observed, state), -1)).chunk(3, -1)
            if self.kind == 'gru':
                state = state + b.sigmoid() * ((a + c.sigmoid() * state).tanh() - state)
            else:
                rate = F.softplus(c if self.kind != 'static' else self.project.bias[-self.width:]) + .05
                state = state + b.sigmoid() * (a.tanh() - state)
                interval = torch.ones_like(gap) if self.kind == 'unit' else gap
                state = state * (-rate * interval[:, None]).exp()
            states.append(state)
        return torch.stack(states, 1)


class ShiftVAE(nn.Module):
    def __init__(self, dimension, kind, width=40, latent=10):
        super().__init__()
        self.kind = kind
        self.project = nn.Sequential(nn.Linear(2 * dimension + 1, width), nn.LayerNorm(width), nn.SiLU())
        self.temporal = Relaxation(width, kind)
        self.prior = nn.Linear(width, 2 * latent)
        self.posterior = nn.Linear(width + 2 * dimension, 2 * latent)
        self.decoder = nn.Sequential(nn.Linear(width + latent, width), nn.SiLU(), nn.Linear(width, 2 * dimension))

    def forward(self, x, delta, objective=False):
        value, mask = x[:, 1:].chunk(2, -1)
        if self.kind == 'unit':
            delta = torch.ones_like(delta)
        h = self.temporal(self.project(torch.cat((x[:, :-1], delta[:, 1:, None].log1p()), -1)), delta[:, 1:])
        if self.kind == 'point':
            h = torch.zeros_like(h)
        mean, logvar = self.prior(h).chunk(2, -1)
        logvar = logvar.clamp(-6, 4)
        loc, spread = self.decoder(torch.cat((h, mean), -1)).chunk(2, -1)
        predict = masked(nll(value, loc, spread), mask)
        if not objective:
            return torch.stack((predict[:, -1], predict.mean(1)), -1)
        posterior, ratio = self.posterior(torch.cat((h, x[:, 1:]), -1)).chunk(2, -1)
        ratio = ratio.clamp(-6, 4)
        z = posterior + torch.randn_like(posterior) * (.5 * ratio).exp()
        loc, spread = self.decoder(torch.cat((h, z), -1)).chunk(2, -1)
        reconstruct = masked(nll(value, loc, spread), mask)
        kl = .5 * (logvar-ratio+((posterior-mean).square()+ratio.exp())*(-logvar).exp()-1).mean()
        return .5 * (predict.mean()+reconstruct.mean()) + .04 * kl

