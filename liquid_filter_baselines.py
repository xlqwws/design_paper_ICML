"""Gaussian DSM-BOCPD and fault-aware IMM on the same prequential residuals."""
from itertools import product

import torch
from torch import Tensor, nn


@torch.jit.script
def dsm_run(y: Tensor, valid: Tensor, gap: Tensor, cfg: Tensor, joint: bool) -> Tensor:
    sigma, robust_width, hazard_rate, inertia, learn = cfg.unbind(0)
    # All run lengths are retained within the 32-sample experimental window.
    cap = y.size(1)+1
    obs_var = sigma.square()
    prior_precision = torch.ones_like(y[:,0:1]) / inertia.square()
    base = torch.zeros_like(prior_precision)
    precision = prior_precision.expand(y.size(0),cap,y.size(2)).clone()
    natural = torch.zeros_like(precision)
    weight = torch.full_like(precision[:,:,:1] if joint else precision,-1.e8)
    weight[:,0] = 0.
    out = torch.jit.annotate(list[Tensor],[])
    for t in range(y.size(1)):
        x = y[:,t:t+1].clamp(-100.,100.)
        present = valid[:,t:t+1]
        mean = natural/precision
        out.append((weight.exp()*mean).sum(dim=1))
        likelihood_var = obs_var + precision.reciprocal()
        log_predict = -.5*((x-mean).square()/likelihood_var + likelihood_var.log())
        if joint:
            log_predict = torch.where(present,log_predict,torch.zeros_like(log_predict)).sum(-1,keepdim=True)
        now = weight + log_predict
        h = (-torch.expm1(-hazard_rate*gap[:,t:t+1].clamp_min(1.).unsqueeze(-1))).clamp(1.e-5,.997)
        reset = torch.logsumexp(now,dim=1,keepdim=True)+h.log()
        growth = now[:,:-1]+torch.log1p(-h)
        after = torch.cat((reset,growth),dim=1)
        after = after - torch.logsumexp(after,dim=1,keepdim=True)
        # For a fixed-variance location family, the DSM loss in mu is quadratic.
        # a=m^2, with m=(1+(x/robust_width)^2)^(-1/2).
        a = (1. + (x/robust_width).square()).reciprocal()
        derivative = -2.*x*a.square()/robust_width.square()
        incr_precision = 2.*learn*a/obs_var.square()
        incr_natural = 2.*learn*(a*x/obs_var.square()-derivative/obs_var)
        update = present
        if joint:
            update = present.any(-1,keepdim=True)
            incr_precision = torch.where(present,incr_precision,torch.zeros_like(incr_precision))
            incr_natural = torch.where(present,incr_natural,torch.zeros_like(incr_natural))
        precision = torch.where(update,torch.cat((prior_precision,precision[:,:-1]+incr_precision),dim=1),precision)
        natural = torch.where(update,torch.cat((base,natural[:,:-1]+incr_natural),dim=1),natural)
        weight = torch.where(update,after,weight)
    return torch.stack(out,dim=1)


@torch.jit.script
def imm_run(y: Tensor, valid: Tensor, gap: Tensor, cfg: Tensor, transition: Tensor) -> Tensor:
    process,measurement = cfg.unbind(0)
    mode_mean = y.new_zeros((y.size(0),3,y.size(2)))
    mode_cov = torch.ones_like(mode_mean)*.60
    w = y.new_full((y.size(0),3),1./3.)
    out = torch.jit.annotate(list[Tensor],[])
    for j in range(y.size(1)):
        mixing = w.unsqueeze(-1)*transition.unsqueeze(0)
        prior = mixing.sum(1)
        alpha = (mixing/prior.unsqueeze(1).clamp_min(1.e-9)).transpose(1,2)
        center = torch.bmm(alpha,mode_mean)
        scatter = mode_cov.unsqueeze(1)+(mode_mean.unsqueeze(1)-center.unsqueeze(2)).square()
        covariance = (alpha.unsqueeze(-1)*scatter).sum(2)
        covariance = covariance + process[None,:,None]*gap[:,j:j+1].clamp_min(.05).unsqueeze(-1)
        out.append((prior.unsqueeze(-1)*center).sum(1))
        mask = valid[:,j:j+1]
        error = torch.where(mask,y[:,j:j+1]-center,torch.zeros_like(center))
        variance = covariance + measurement[None,:,None]
        log_p = -.5*(error.square()/variance+variance.log())
        posterior = prior.clamp_min(1.e-9).log()+(log_p*mask).sum(-1)
        w = posterior.softmax(1)
        gain = covariance/variance
        mode_mean = center+gain*error
        mode_cov = torch.where(mask,(1.-gain)*covariance,covariance)
    return torch.stack(out,dim=1)


class DSMBOCPD(nn.Module):
    def __init__(self,cfg=(.6,2.,.05,1.5,.12),joint=False):
        super().__init__()
        self.register_buffer('cfg',torch.tensor(cfg))
        self.joint=joint

    def forward(self,y,m,dt):
        return dsm_run(y,m,dt,self.cfg,self.joint)


class IMM(nn.Module):
    def __init__(self,cfg=(.25,.30,.85,.88)):
        super().__init__()
        sensor,jump,stay,burst = cfg
        self.register_buffer('cfg',torch.tensor([[.012,jump,.010],[sensor,sensor,5.0]]))
        t = [[.94,.035,.025], [1.-stay-.055,stay,.055], [1.-burst-.035,.035,burst]]
        self.register_buffer('transition',torch.tensor(t))

    def forward(self,y,m,dt):
        return imm_run(y,m,dt,self.cfg,self.transition)


def candidates(name):
    if name in ('bocpd','bocpd_joint'):
        return [(.6,width,h,prior,learn) for width,h,prior,learn in product(
            (1.1,3.),(.025,.09),(.8,2.0),(.045,.19))]
    return [(v,q,s,f) for v,q,s,f in product((.12,.34),(.25,1.1),(.70,.88),(.72,.89))]
