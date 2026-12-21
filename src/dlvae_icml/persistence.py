"""Deployable tensor interface for the two frozen DL-VAE paths.

Inputs [B,8,2D] use the source transforms from panel.py. Validation constants
and calibration thresholds are fixed at export, never estimated on a query.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from .guarded import masked

class PersistentDLVAE(nn.Module):
    def __init__(self,legacy,liquid,scale,q,threshold,cap=.75,increment=.25):
        super().__init__()
        self.legacy=legacy
        self.liquid=liquid
        self.cap=cap
        self.increment=increment
        self.register_buffer('constants',torch.tensor([scale,q,threshold],dtype=torch.float64))
        self.eval()

    def forward(self,x):
        if x.ndim!=3 or x.size(1)!=8 or x.size(-1)!=self.liquid.d*2:
            raise ValueError("Expected a batch of eight-record normalized windows with masks")
        y,m=x.chunk(2,-1)
        mu=self.legacy.enc(y).chunk(2,-1)[0]
        r=(self.legacy.dec(mu)-y).abs()
        s=masked(r+F.softplus(-2*r)-math.log(2),m).clamp_min(0).double()
        scale,q,threshold=self.constants.unbind()
        z=torch.log1p(s/scale)
        e=(z-q).clamp_min(0)
        boost=torch.minimum(e[:,-1],e[:,:-1].mean(1)).clamp_max(self.cap)
        l=self.liquid(x)
        increment=(l['liquid'].double()-l['null'].double()).clamp(0,self.increment)
        score=z[:,-1]+boost+increment
        return dict(score=score,alert=score>threshold,endpoint=z[:,-1],persistence=boost,innovation=increment)

