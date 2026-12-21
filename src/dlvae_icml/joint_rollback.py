"""Causal counterevidence in sensor space and bounded feedback-history rollback."""
from typing import NamedTuple, Tuple

import torch
from torch import Tensor


class RollbackPlan(NamedTuple):
    start: Tensor
    anchor: Tensor
    endpoint: Tensor


@torch.jit.script
def observe_reversals(values: Tensor, available: Tensor, gaps: Tensor, reference_scale: Tensor,
                      min_jump: float=.65, max_history: int=24) -> RollbackPlan:
    """At time t, emit only revisions justified by the observation available at t.

    The detector is independent of the potentially affected host predictions.
    Inputs are B×T×C standardized values, the availability mask, and B×T gaps.
    `start[b,t,c]` is -1 when that channel has no revision at t.
    """
    z=torch.zeros_like(values[:,0])
    center=z.clone(); shift=z.clone(); support=z.clone(); evidence=z.clone()
    init=torch.zeros_like(available[:,0])
    opening=torch.full_like(values[:,0],-1,dtype=torch.long)
    starts=torch.jit.annotate(list[Tensor],[])
    anchors=torch.jit.annotate(list[Tensor],[])
    ends=torch.jit.annotate(list[Tensor],[])
    scale=reference_scale.clamp_min(.08)
    for t in range(values.size(1)):
        present=available[:,t]
        sample=torch.where(present,values[:,t],center)
        first=present & ~init
        center=torch.where(first,sample,center)
        init=init|present
        distance=sample-center
        active=opening>=0
        error0=(distance/scale).clamp(-1.e5,1.e5)
        error1=((distance-shift)/scale).clamp(-1.e5,1.e5)
        llr=2.*(torch.log1p(error0.square()/3.)-torch.log1p(error1.square()/3.))
        gap=gaps[:,t:t+1]
        ever=present & (gap>0.) & active
        agrees=ever & (llr>.37)
        count=support+agrees.to(z.dtype)
        credit=torch.where(ever,llr.clamp(-2.5,2.5),z)
        running=(evidence+credit).clamp(-8.,14.)
        near=distance.abs()<=.46*shift.abs()+.15*scale
        obvious=ever & (support>=2.) & (running<evidence) & (llr<-.87) & near
        quorum=(obvious.sum(dim=-1,keepdim=True)>=2)
        solo=(shift.abs()>=torch.maximum(3.7*scale,1.25*min_jump*torch.ones_like(scale))) & (support>=3.)
        revert=obvious & (quorum|solo)
        starts.append(torch.where(revert,opening,torch.full_like(opening,-1)))
        anchors.append(center)
        ends.append(sample)

        expiration=active & (t-opening>=max_history)
        abandon=ever & (running< -3.2)
        cleared=revert|expiration|abandon
        stable_shift=expiration & (running>=2.) & (support>=6.)
        center=torch.where(stable_shift,center+shift,center)
        distance=sample-center
        idle=~active|cleared
        far=present & (distance.abs()>torch.maximum(2.4*scale, min_jump*torch.ones_like(scale)))
        pair=far.sum(-1,keepdim=True)>=2
        strong=distance.abs()>=torch.maximum(3.8*scale,1.15*min_jump*torch.ones_like(scale))
        new=idle & far & (pair|strong) & ~first & ~revert
        if t<3:
            new=torch.zeros_like(new)
        residual=scale*torch.tanh(distance/scale)
        center=center+torch.where(idle & present & ~new,.32*residual,z)
        shift=torch.where(idle,torch.where(new,distance,z),shift+torch.where(agrees,.30*scale*torch.tanh((distance-shift)/scale),z))
        opening=torch.where(idle,torch.where(new,torch.full_like(opening,t),torch.full_like(opening,-1)),opening)
        support=torch.where(idle,new.to(z.dtype),count)
        evidence=torch.where(idle,z,running)
    return RollbackPlan(torch.stack(starts,1),torch.stack(anchors,1),torch.stack(ends,1))


@torch.jit.script
def revise_prefix(history: Tensor, valid: Tensor, start: Tensor, left: Tensor, right: Tensor,
                  release: int) -> Tuple[Tensor,Tensor]:
    """Replace previously admitted candidate values using the now available endpoints.

    Returned mask identifies revised entries, so the state replay can discount
    synthesized feedback instead of recording it as independent evidence.
    The current observation, later entries, and availability are preserved.
    """
    t=torch.arange(history.size(1),device=history.device).view(1,-1,1)
    begins=start.unsqueeze(1)
    selected=(begins>=0) & (t>=begins) & (t<release) & valid
    progress=(t-begins+1).to(history.dtype)/(release-begins+1).clamp_min(1).to(history.dtype)
    interp=left.unsqueeze(1)+progress*(right-left).unsqueeze(1)
    return torch.where(selected,interp,history),selected
