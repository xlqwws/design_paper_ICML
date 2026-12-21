"""Suppress immediate trial re-entry while a host settles after a rollback."""
from typing import Optional, Tuple

import torch
from torch import Tensor

from .accumulating_liquid import AccumulatingLiquid, EvidenceState, Transition, _advance, _read, _step


@torch.jit.script
def _retreat(prior: EvidenceState,y: Tensor,visible: Tensor,dt: Tensor,params: Tensor, wait: int,
             archive: int, observations: int) -> Tuple[EvidenceState,Transition]:
    candidate,info=_step(prior,y,visible,dt,params,0,wait,archive)
    in_recovery=(prior.support==0.) & (prior.evidence<0.)
    entering=info.revoked
    block=in_recovery|entering
    scale,slow,_,_,_,_,_,_,_=params.unbind(0)
    innovation=torch.where(visible,y-prior.anchor,torch.zeros_like(y))
    fallback=prior.anchor+slow*scale*torch.tanh(innovation/scale)
    credit=(visible & (dt>0.)).to(y.dtype)
    counter=(prior.evidence+credit).clamp_max(0.)
    counter=torch.where(entering,torch.full_like(counter,-float(observations)),counter)
    empty=torch.zeros_like(y)
    return EvidenceState(torch.where(block,fallback,candidate.anchor),
                         torch.where(block,empty,candidate.proposal),
                         torch.where(block,empty,candidate.mass),
                         torch.where(block,counter,candidate.evidence),
                         torch.where(block,empty,candidate.support),
                         torch.where(block,empty,candidate.lease)),info


@torch.jit.script
def _scan_retreat(y: Tensor,gap: Tensor,valid: Tensor,s: EvidenceState,tau: Tensor,params: Tensor,
                  wait: int,archive: int,observations: int) -> Tuple[Tensor,EvidenceState]:
    saved=torch.jit.annotate(list[Tensor],[])
    for t in range(y.size(1)):
        dt=gap[:,t:t+1]
        prior=_advance(s,dt,tau)
        # Evidence encodes a count during retreat. Missing/long gaps may weaken
        # active-trial evidence, but cannot spend recovery observations.
        recovered=torch.where((s.support==0.) & (s.evidence<0.),s.evidence,prior.evidence)
        prior=EvidenceState(prior.anchor,prior.proposal,prior.mass,recovered,prior.support,prior.lease)
        saved.append(_read(prior,0))
        s,_=_retreat(prior,y[:,t],valid[:,t],dt,params,wait,archive,observations)
    return torch.stack(saved,dim=1),s


class RetreatLiquid(AccumulatingLiquid):
    """A short rollback recovery state before opening another trial."""

    def __init__(self,channels: int,observations: int=2):
        super().__init__(channels)
        if observations<1:
            raise ValueError('recovery needs at least one observed sample')
        self.observations=observations

    def advance(self,gap: Tensor,state: EvidenceState) -> Tuple[Tensor,EvidenceState]:
        out,prior=super().advance(gap,state)
        counter=torch.where((state.support==0.) & (state.evidence<0.),state.evidence,prior.evidence)
        return out,EvidenceState(prior.anchor,prior.proposal,prior.mass,counter,prior.support,prior.lease)

    def assimilate(self,prior: EvidenceState,y: Tensor,valid: Tensor,gap: Tensor
                   ) -> Tuple[EvidenceState,Transition]:
        _,params=self.coefficients()
        return _retreat(prior,y,valid,gap.clamp_min(0.).unsqueeze(-1),params,self.wait,
                        self.archive_after,self.observations)

    def forward(self,y: Tensor,gap: Tensor,valid: Tensor,state: Optional[EvidenceState]=None
                ) -> Tuple[Tensor,EvidenceState]:
        if state is None:
            state=self.initial_state(y.new_zeros((y.size(0),y.size(2))))
        if y.size(1)==0:
            return y,state
        return _scan_retreat(y,gap.clamp_min(0.),valid,state,*self.coefficients(),self.wait,
                             self.archive_after,self.observations)
