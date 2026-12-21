"""Temporal residual constrained against a fixed supervised prototype score."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .multiscale_vae import MultiScaleVAE
from .tail_rank import risk


class AnchoredResidualVAE(MultiScaleVAE):
    def __init__(self, scales, cell, cap):
        super().__init__(14,29,scales,cell)
        self.cap=cap
        self.modulator=nn.Sequential(nn.Linear(15,24),nn.SiLU(),nn.Linear(24,1))
        self.residual=nn.Sequential(nn.Linear(32,24),nn.SiLU(),nn.Linear(24,1))

    def correction(self,x,history,valid,precision,anchor):
        state=self.context(history,valid,precision)
        centered=self.residual(state)-self.residual(self.anchor)
        gate=self.modulator(torch.column_stack((x,anchor.clamp(-6,6)))).sigmoid()
        return self.cap*(centered.tanh()*gate).squeeze(-1)

    def score(self,x,history,valid,precision,anchor):
        return anchor+self.correction(x,history,valid,precision,anchor)


def normal_tail_promotion(candidate,anchor,fraction):
    """Penalize upward corrections near each capture's own alarm boundary."""
    size=max(1,math.ceil(candidate.shape[1]*fraction))
    hot=candidate.topk(size,dim=1).indices
    original=anchor.topk(size,dim=1).indices
    delta=candidate-anchor
    promoted=torch.cat((delta.gather(1,hot),delta.gather(1,original)),dim=1)
    return promoted.relu().square().mean(dim=1).max()


def anchored_objective(negative,positive,guards,guard_anchors,alpha,method):
    if method=='bce':
        return .5*(F.softplus(negative).mean()+F.softplus(-positive).mean())
    ranking=risk(negative,positive,alpha,'group')
    if method=='unconstrained':
        return ranking
    return ranking+4*normal_tail_promotion(guards,guard_anchors,alpha)
