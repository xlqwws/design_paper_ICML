"""Predictive liquid/GRU model and capture-balanced low-FPR risk."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .multiscale_vae import MultiScaleVAE


class TailRankVAE(MultiScaleVAE):
    def __init__(self, dimensions, scales, kind, context=True):
        super().__init__(dimensions,2*dimensions+1,scales,kind)
        self.use_context=context
        self.flow=nn.Sequential(nn.Linear(dimensions,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.anchor_score=nn.Linear(32,1)
        self.temporal_score=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        self.reliability=nn.Linear(32,1)

    def forward(self,x,history,valid,precision,auxiliary=False):
        state=self.context(history,valid,precision) if self.use_context else self.anchor.expand(len(x),-1)
        f=self.flow(x)
        delta=self.temporal_score(torch.cat((state,f),dim=-1)).tanh()
        score=(self.anchor_score(f)+2*self.reliability(f).sigmoid()*delta).squeeze(-1)
        if not auxiliary:
            return score
        p,lp=self.prior(state).chunk(2,-1)
        q,lq=self.posterior(torch.cat((state,x),-1)).chunk(2,-1)
        lp,lq=lp.clamp(-6,4),lq.clamp(-6,4)
        kl=.5*(lp-lq+((q-p).square()+lq.exp())*(-lp).exp()-1).mean(-1)
        latent=q+torch.randn_like(q)*(.5*lq).exp()
        loss=.5*(self.likelihood(x,state,p)+self.likelihood(x,state,latent))+.05*kl
        return score,loss


def risk(negative,positive,alpha,mode):
    """Arrays are batch x rows. Each row group is a distinct source capture or family."""
    bce=.5*(F.softplus(negative).mean()+F.softplus(-positive).mean())
    if mode=='bce':
        return bce
    if mode=='pooled':
        negative=negative.reshape(1,-1)
    hard=negative.topk(max(1,math.ceil(alpha*negative.shape[1])),dim=1).values
    pair=F.softplus(hard[:,None,:,None]-positive[None,:,None,:]).mean((2,3))
    if mode=='pooled':
        low=pair.mean()
    else:
        low=(torch.logsumexp(2*pair.flatten(),dim=0)-math.log(pair.numel()))/2
    return bce+2*low
