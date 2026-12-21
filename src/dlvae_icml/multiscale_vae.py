"""Predictive VAE over completed history bins at resolved physical time scales."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def gated_average(state,logits,available):
    # Softmax among eligible scales. All-missing rows use an exact zero history.
    weights=torch.softmax(logits.masked_fill(~available,-10000),dim=1)*available
    weights=weights/weights.sum(1,keepdim=True).clamp_min(1e-10)
    return (weights[...,None]*state).sum(1)


class MultiScaleVAE(nn.Module):
    def __init__(self,features,context,scales,kind='liquid',hidden=32,latent=8,resolution_multiple=4):
        super().__init__()
        self.kind=kind
        self.resolution_multiple=resolution_multiple
        self.inventory=features
        self.register_buffer('scales',torch.tensor(scales,dtype=torch.float32))
        self.source=nn.Linear(context,hidden)
        self.scale=nn.Embedding(len(scales),hidden)
        self.cell=nn.Linear(2*hidden,3*hidden)
        self.gate=nn.Linear(hidden,1)
        self.anchor=nn.Parameter(torch.zeros(hidden))
        self.prior=nn.Linear(hidden,2*latent)
        self.posterior=nn.Sequential(nn.Linear(hidden+features,hidden),nn.SiLU(),nn.Linear(hidden,2*latent))
        self.decoder=nn.Sequential(nn.Linear(hidden+latent,hidden),nn.SiLU(),nn.Linear(hidden,2*features))

    def context(self,w,valid,resolution):
        b,k,t,_=w.shape
        width=self.anchor.numel()
        h=w.new_zeros((b,k,width))
        enc=self.source(w)+self.scale.weight[None,:,None,:]
        if self.kind=='point':return h[:,0]+self.anchor
        for i in range(t):
            if self.kind=='gru':
                # A standard reset/update GRU with a single bias to match the liquid cell.
                x_n,x_z,x_r=F.linear(enc[:,:,i],self.cell.weight[:,:width],self.cell.bias).chunk(3,-1)
                h_n,h_z,h_r=F.linear(h,self.cell.weight[:,width:]).chunk(3,-1)
                reset=(x_r+h_r).sigmoid()
                update=(x_z+h_z).sigmoid()
                proposal=(x_n+reset*h_n).tanh()
                candidate=update*h+(1-update)*proposal
            else:
                raw,gate,rate=self.cell(torch.cat((enc[:,:,i],h),-1)).chunk(3,-1)
                proposal=h+gate.sigmoid()*(raw.tanh()-h)
                candidate=proposal*torch.exp(-F.softplus(rate))
            h=torch.where(valid[:,:,i,None],candidate,h)
        available=valid.any(-1)
        if self.kind!='ungated':available=available&(self.scales[None]>=self.resolution_multiple*resolution[:,None])
        if self.kind=='single':
            available=available&(self.scales[None]==60)
        return gated_average(h,self.gate(h).squeeze(-1),available)+self.anchor

    def likelihood(self,x,h,z):
        loc,ls=self.decoder(torch.cat((h,z),-1)).chunk(2,-1)
        sd=(.08+F.softplus(ls)).clamp_max(5.)
        return (sd.log()+2.5*torch.log1p(((x-loc)/sd).square()/4)+math.log(8/3)).mean(-1)

    def forward(self,x,w,valid,resolution,loss=False):
        h=self.context(w,valid,resolution)
        p,lp=self.prior(h).chunk(2,-1)
        lp=lp.clamp(-6,4)
        q,lq=self.posterior(torch.cat((h,x),-1)).chunk(2,-1)
        lq=lq.clamp(-6,4)
        kl=.5*(lp-lq+((q-p).square()+lq.exp())*(-lp).exp()-1).mean(-1)
        pred=self.likelihood(x,h,p)
        if not loss:return torch.stack((pred,kl),1)
        z=q+torch.randn_like(q)*(.5*lq).exp()
        return (.5*(pred+self.likelihood(x,h,z))+.05*kl).mean()

