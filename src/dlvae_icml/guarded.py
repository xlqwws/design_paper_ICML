"""DL-VAE with bounded influence of history on endpoint decisions. PyTorch 1.13."""
import math
import torch
from torch import nn
import torch.nn.functional as F

def masked(a,m):
    return (a*m).sum(-1)/m.sum(-1).clamp_min(1)

def nll(x,loc,raw,gauss=False):
    scale=.03+F.softplus(raw)
    r2=((x-loc)/scale).square()
    if gauss:
        return scale.log()+.5*(r2+math.log(2*math.pi))
    return scale.log()+2.5*torch.log1p(r2/4)+math.log(8/3)

def bounded(anchor,conditional,mask,budget):
    return masked(anchor+(conditional-anchor).clamp(-budget,budget),mask)

class Liquid(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.affine=nn.Linear(2*h,3*h)
    def forward(self,x,dt=None):
        state=torch.zeros_like(x[:,0])
        states=[]
        for i,u in enumerate(x.unbind(1)):
            a,g,tau=self.affine(torch.cat([u,state],-1)).chunk(3,-1)
            gap=1. if dt is None else dt[:,i].clamp_min(0)
            step=-torch.expm1(-gap/(.01+F.softplus(tau)))
            state=state+step*g.sigmoid()*(a.tanh()-state)
            states.append(state)
        return torch.stack(states,1)

class GuardedDLVAE(nn.Module):
    """Shared decoder with a learned null-history path. Inference never sees q."""
    def __init__(self,d,h,z,kind,budget):
        super().__init__()
        self.kind=kind
        self.d=d
        self.budget=budget
        self.proj=nn.Sequential(nn.Linear(2*d,h),nn.SiLU(),nn.LayerNorm(h))
        if kind in ('gru','lstm'):
            self.cell=(nn.GRU if kind=='gru' else nn.LSTM)(h,h,batch_first=True)
        elif kind=='transformer':
            self.pos=nn.Parameter(torch.randn(1,32,h)*.02)
            self.cell=nn.TransformerEncoderLayer(h,4,h*2,dropout=0,batch_first=True)
        else:
            self.cell=Liquid(h)
        self.null=nn.Parameter(torch.zeros(1,h))
        self.prior=nn.Linear(h,2*z)
        self.posterior=nn.Sequential(nn.Linear(h+2*d,h),nn.SiLU(),nn.Linear(h,2*z))
        self.decode=nn.Sequential(nn.Linear(z+h,h),nn.SiLU(),nn.Linear(h,2*d))
    def context(self,x):
        if self.kind=='anchor_only' or x.size(1)==1:
            return self.null.expand(x.size(0),-1)
        u=self.proj(x[:,:-1])
        if self.kind in ('gru','lstm'): return self.cell(u)[0][:,-1]
        if self.kind=='transformer': return self.cell(u+self.pos[:,:u.size(1)])[:,-1]
        return self.cell(u)[:,-1]
    def likelihood(self,h,z,y):
        mu,raw=self.decode(torch.cat([h,z],-1)).chunk(2,-1)
        return nll(y,mu,raw,self.kind=='gaussian')
    def forward(self,x,train_loss=False):
        y,m=x[:,-1].chunk(2,-1)
        h=self.context(x)
        h=torch.cat([h,self.null.expand_as(h)])
        p,lp=self.prior(h).chunk(2,-1)
        lp=lp.clamp(-7,5)
        yy=y.repeat(2,1)
        if train_loss:
            mm=m.repeat(2,1)
            if self.kind=='deterministic':
                return masked(self.likelihood(h,p,yy),mm).mean()
            q,lq=self.posterior(torch.cat([h,x[:,-1].repeat(2,1)],-1)).chunk(2,-1)
            lq=lq.clamp(-7,5)
            kl=.5*(lp-lq+((q-p).square()+lq.exp())*(-lp).exp()-1).mean(-1)
            z=q+torch.randn_like(q)*(.5*lq).exp()
            # Predictive auxiliary loss matches the plug-in test score.
            rec=masked(self.likelihood(h,z,yy),mm)
            pred=masked(self.likelihood(h,p,yy),mm)
            return (.5*(rec+pred)+.05*kl).mean()
        c,a=self.likelihood(h,p,yy).chunk(2,0)
        result={self.kind:bounded(a,c,m,self.budget)}
        if self.kind=='liquid':
            result.update(uncapped=masked(c,m),null=masked(a,m),average=masked(.5*(a+c),m),
                          cap005=bounded(a,c,m,.05),cap100=bounded(a,c,m,1.))
        return result

class Legacy(nn.Module):
    # The length-one tanh RNN with zero state reduces to a tanh projection.
    def __init__(self,d,h,z):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(d,h),nn.Tanh(),nn.Linear(h,2*z))
        self.dec=nn.Sequential(nn.Linear(z,h),nn.ReLU(),nn.Linear(h,d))
    def forward(self,x,train_loss=False):
        y,m=x[:,-1].chunk(2,-1)
        mu,lv=self.enc(y).chunk(2,-1)
        lv=lv.clamp(-10,6)
        z=mu+torch.randn_like(mu)*(.5*lv).exp() if train_loss else mu
        r=(self.dec(z)-y).abs()
        rec=masked(r+F.softplus(-2*r)-math.log(2),m)
        if train_loss:
            return (rec+.0005*(mu.square()+lv.exp()-lv-1).sum(-1)).mean()
        return {'legacy':rec}

class ACED(nn.Module):
    """Normal-only torch control for the original window score, matched hidden width."""
    def __init__(self,d,h,z):
        super().__init__()
        self.gate=nn.Linear(2*d,d)
        self.enc=nn.Sequential(nn.Linear(2*d,h),nn.SiLU(),nn.LayerNorm(h),nn.Dropout(.1))
        self.cell=Liquid(h)
        self.post=nn.Linear(h,2*z)
        self.means=nn.Parameter(torch.randn(4,z)*.05)
        self.scales=nn.Parameter(torch.zeros(4,z))
        self.logits=nn.Parameter(torch.zeros(4))
        self.initial=nn.Linear(z,h)
        self.project=nn.Linear(z+1,h)
        self.dec=nn.GRU(h,h,batch_first=True)
        self.out=nn.Linear(h,2*d)
    def encode(self,x):
        y,m=x.chunk(2,-1)
        u=self.enc(torch.cat([y*self.gate(x).sigmoid(),m],-1))
        s=self.cell(u)
        mu,lv=self.post(s.mean(1)).chunk(2,-1)
        return mu,lv.clamp(-10,6),s
    def forward(self,x,train_loss=False):
        y,m=x.chunk(2,-1)
        mu,lv,s=self.encode(x)
        z=mu+torch.randn_like(mu)*(.5*lv).exp() if train_loss else mu
        sd=F.softplus(self.scales)+.001
        l=-.5*(((z[:,None]-self.means)/sd).square()+2*sd.log()+math.log(2*math.pi)).sum(-1)
        lp=torch.logsumexp(l+self.logits.log_softmax(0),1)
        time=torch.linspace(1/x.size(1),1,x.size(1),device=x.device).view(1,-1,1).expand(len(x),-1,-1)
        u=F.silu(self.project(torch.cat([z[:,None].expand(-1,x.size(1),-1),time],-1)))
        loc,raw=self.out(self.dec(u,self.initial(z).tanh()[None])[0]).chunk(2,-1)
        rec=masked(nll(y,loc,raw).flatten(1),m.flatten(1))
        if train_loss:
            lq=-.5*(math.log(2*math.pi)+lv+(z-mu).square()*(-lv).exp()).sum(-1)
            mm=m*(torch.rand_like(m)>.15)
            mc=self.encode(torch.cat([(y+.05*torch.randn_like(y))*mm,mm],-1))[0]
            return (rec+.01*(lq-lp)/z.size(1)).mean()+.1*(mu-mc).square().mean()+.01*s.diff(dim=1).square().mean()
        return {'aced':rec-.15*lp/z.size(1),'aced_no_prior':rec}

def make_model(kind,d,cfg):
    h,z=cfg['hidden'],cfg['z']
    if kind=='legacy': return Legacy(d,128,32)
    if kind=='aced': return ACED(d,h,z)
    return GuardedDLVAE(d,h,z,kind,cfg['budget'])

