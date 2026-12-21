"""Fast liquid trial with a reversible lease and evidence-gated permanent memory."""
from typing import NamedTuple, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class EvidenceState(NamedTuple):
    anchor: Tensor
    proposal: Tensor
    mass: Tensor
    evidence: Tensor
    support: Tensor
    lease: Tensor


class Transition(NamedTuple):
    evidence_increment: Tensor
    revoked: Tensor
    archived: Tensor


@torch.jit.script
def _advance(s: EvidenceState, gap: Tensor, tau: Tensor) -> EvidenceState:
    stale = torch.exp(-torch.relu(gap - 1.) / tau)
    return EvidenceState(s.anchor, s.proposal, s.mass * stale,
                         s.evidence * stale, s.support, s.lease * stale)


@torch.jit.script
def _read(s: EvidenceState, mode: int) -> Tensor:
    trial = s.mass if mode != 1 else torch.zeros_like(s.mass)
    return s.anchor + (s.lease + (1. - s.lease) * trial) * s.proposal


@torch.jit.script
def _pair(activity: Tensor) -> Tensor:
    cnt = activity.size(-1)
    if cnt < 3:
        return torch.zeros_like(activity)
    remaining = activity.sum(-1, keepdim=True) - activity
    moment = activity.square().sum(-1, keepdim=True) - activity.square()
    return ((remaining.square() - moment) / float((cnt - 1) * (cnt - 2))).clamp(0.,1.)


@torch.jit.script
def _step(s: EvidenceState, y: Tensor, valid: Tensor, gap: Tensor, params: Tensor, mode: int,
          wait: int, archive_after: int) -> Tuple[EvidenceState, Transition]:
    scale, slow, radius, init, peak, refine, threshold, tail, confirm = params.unbind(0)
    error = torch.where(valid, y - s.anchor, torch.zeros_like(y))
    active = s.support > 0.
    e0 = (error/scale).clamp(-1.e6,1.e6)
    e1 = ((error-s.proposal)/scale).clamp(-1.e6,1.e6)
    bf = 2.*(torch.log1p(e0.square()/3.)-torch.log1p(e1.square()/3.))
    signed = bf.clamp(-2.5,2.5)
    evidence = (s.evidence + torch.where(active & valid,signed,torch.zeros_like(signed))).clamp(-8.,12.)
    support_step = active & valid & (gap>0.) & (signed>.18)
    count = s.support + support_step.to(y.dtype)
    near_anchor = error.abs() < torch.maximum(.56*s.proposal.abs(),1.25*scale)
    abort = valid & active & (((signed < -.72)&near_anchor) | (evidence < -1.))
    if mode == 2:
        abort = torch.zeros_like(abort)

    # Credit flows only from observations predicted by the *previous* proposal.
    toward = radius*torch.tanh((error-s.proposal)/radius)
    improved = s.proposal + torch.where(support_step,refine*toward,torch.zeros_like(toward))
    p = torch.where(active & valid, (s.mass + .27*signed*(peak-s.mass)).clamp(0.,.94), s.mass)
    minimum = 2 if mode == 3 else wait
    eligible = support_step & (count >= float(minimum)) & (evidence >= 2.)
    lease = torch.where(eligible,s.lease + confirm*(1.-s.lease),s.lease)
    archive = eligible & (count >= float(archive_after)) & (lease > .70) & ~abort
    anchor = s.anchor + torch.where(archive, improved*lease, torch.zeros_like(improved))

    # A rejected proposal is discarded before it can affect the new anchor.
    idle = ~active | abort | archive
    residual = torch.where(valid,y-anchor,torch.zeros_like(y))
    activation = -torch.expm1(-torch.relu((residual.abs()-threshold)/scale))
    admissible = torch.exp(-.5*(torch.relu(residual.abs()-tail)/(scale+.31)).square())
    salience = activation * admissible
    pnew = salience * (init + (peak-init)*_pair(salience))
    start = idle & valid & (pnew>.12) & ~archive
    stable = slow*scale*torch.tanh(residual/scale)
    anchor = anchor + torch.where(idle & ~start & ~archive,stable,torch.zeros_like(stable))
    qnew = radius*torch.tanh(residual/radius)
    zero = torch.zeros_like(y)
    state = EvidenceState(anchor,torch.where(idle,torch.where(start,qnew,zero),improved),
                          torch.where(idle,torch.where(start,pnew,zero),p),
                          torch.where(idle,zero,evidence),
                          torch.where(idle,start.to(y.dtype),count),torch.where(idle,zero,lease))
    return state,Transition(torch.where(active & valid,signed,zero),abort,archive)


@torch.jit.script
def _scan(y: Tensor, gap: Tensor, valid: Tensor, s: EvidenceState, tau: Tensor, params: Tensor,
          mode: int, wait: int, archive_after: int) -> Tuple[Tensor,EvidenceState]:
    saved = torch.jit.annotate(list[Tensor],[])
    for t in range(y.size(1)):
        dt = gap[:,t:t+1]
        prior = _advance(s,dt,tau)
        saved.append(_read(prior,mode))
        s,_ = _step(prior,y[:,t],valid[:,t],dt,params,mode,wait,archive_after)
    return torch.stack(saved,dim=1),s


class AccumulatingLiquid(nn.Module):
    """Separate trial readout, reversible lease, and archived correction.

    `y` means the original available observation minus the frozen host forecast.
    `advance` issues the correction before the current measurement. A caller then
    uses `assimilate` with the returned prior when that measurement arrives.
    """

    def __init__(self, channels: int, mode: str = 'accumulating', wait: int = 9, archive_after: int = 24):
        super().__init__()
        if not 1 < wait < archive_after or channels < 1:
            raise ValueError('require positive channels and 1 < wait < archive_after')
        self.mode = {'accumulating':0,'no_fast':1,'no_revoke':2,'early_lease':3}[mode]
        self.wait, self.archive_after = wait,archive_after
        self.raw = nn.Parameter(torch.tensor([-.62,-.15,2.30,.30,1.05,-.30,-.55,1.3,.2,6.])
                                .unsqueeze(1).repeat(1,channels))

    def coefficients(self) -> Tuple[Tensor, Tensor]:
        scale, slow, depth, initial, ceiling, refine, threshold, tail, confirm, tau = self.raw.unbind(0)
        initial = .8*initial.sigmoid()
        ceiling = initial + (.97-initial)*ceiling.sigmoid()
        threshold = .06+.60*threshold.sigmoid()
        packed = torch.stack((.10+F.softplus(scale),.30*slow.sigmoid(),1.+F.softplus(depth),
                              initial,ceiling,.65*refine.sigmoid(),threshold,
                              threshold+.85+F.softplus(tail),.10+.80*confirm.sigmoid()))
        return .10+F.softplus(tau),packed

    @staticmethod
    def initial_state(reference: Tensor) -> EvidenceState:
        z = torch.zeros_like(reference)
        return EvidenceState(z,z,z,z,z,z)

    def advance(self, gap: Tensor, state: EvidenceState) -> Tuple[Tensor,EvidenceState]:
        tau,_ = self.coefficients()
        prior = _advance(state,gap.clamp_min(0.).unsqueeze(-1),tau)
        return _read(prior,self.mode),prior

    def assimilate(self, prior: EvidenceState,y: Tensor,valid: Tensor,gap: Tensor
                   ) -> Tuple[EvidenceState,Transition]:
        _,params = self.coefficients()
        return _step(prior,y,valid,gap.clamp_min(0.).unsqueeze(-1),params,self.mode,self.wait,self.archive_after)

    def forward(self,y: Tensor,gap: Tensor,valid: Tensor,state: Optional[EvidenceState]=None
                ) -> Tuple[Tensor,EvidenceState]:
        if state is None:
            state = self.initial_state(y.new_zeros((y.size(0),y.size(2))))
        if y.size(1)==0:
            return y,state
        return _scan(y,gap.clamp_min(0.),valid,state,*self.coefficients(),self.mode,self.wait,self.archive_after)
