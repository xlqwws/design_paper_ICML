"""Small bilateral residual restricted to an anchor's threshold neighborhood."""
import torch
from torch import nn
from .multiscale_vae import MultiScaleVAE


class LocalResidual(MultiScaleVAE):
    def __init__(self,scales,cell,cap=.15,width=.6):
        super().__init__(14,29,scales,cell)
        self.cap=cap
        self.width=width
        self.head=nn.Sequential(nn.Linear(47,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,x,h,mask,q,anchor,center,local=True):
        state=self.context(h,mask,q)
        offset=(anchor-center)/self.width
        raw=self.head(torch.cat((x,state,offset.clamp(-2,2)[:,None]),-1)).squeeze(-1)
        support=mask.flatten(1).any(1).to(x.dtype)
        window=(1-offset.abs()).clamp_min(0) if local else torch.ones_like(offset)
        delta=self.cap*raw/(1+raw.abs())*window*support
        return delta,raw
