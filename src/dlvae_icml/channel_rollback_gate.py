"""Channel-local acceptance of proposed history expansion using prior forecasts."""
from typing import NamedTuple

import torch
from torch import Tensor

from dlvae_icml.joint_rollback import RollbackPlan
from dlvae_icml.qualified_rollback import track_recovery


class ChannelSelection(NamedTuple):
    forecast: Tensor
    accepted: Tensor


@torch.jit.script
def independent_recovery(values: Tensor, available: Tensor, gaps: Tensor, scale: Tensor,
                         horizon: int = 48) -> RollbackPlan:
    """A channel must propose on its own, with no access to peer observations."""
    b,t,c=values.shape
    value=values.transpose(1,2).reshape(b*c,t,1)
    mask=available.transpose(1,2).reshape_as(value)
    time=gaps[:,None,:].expand(b,c,t).reshape(b*c,t)
    noise=scale[None,:].expand(b,c).reshape(b*c,1)
    plan=track_recovery(value,mask,time,noise,True,horizon).plan
    return RollbackPlan(plan.start.reshape(b,c,t).transpose(1,2),
                        plan.anchor.reshape(b,c,t).transpose(1,2),
                        plan.endpoint.reshape(b,c,t).transpose(1,2))


@torch.jit.script
def accept_expansion(raw: Tensor, visible: Tensor, local: Tensor, shadow: Tensor,
                     proposal: Tensor, scale: Tensor, window: int = 4) -> ChannelSelection:
    """At least two observed wins are required in the last `window` records.

    Feedback from the current readout can influence the next forecast only.
    The trusted fallback is the local prediction, across all channels that
    have not independently authorized a shadow.
    """
    scale=scale.clamp_min(.10)
    history=torch.zeros_like(local[:,0]).unsqueeze(0).repeat(window,1,1)
    opened=torch.full_like(proposal[:,0],-1)
    forecasts=torch.jit.annotate(list[Tensor],[])
    decisions=torch.jit.annotate(list[Tensor],[])
    for t in range(raw.size(1)):
        active=(opened>=0)&(t-opened<=12)
        net=history.sum(0)
        wins=(history>.11).sum(0)
        allowed=active&(wins>=2)&(net>.55)
        confidence=torch.where(allowed,torch.sigmoid(net),torch.zeros_like(net))
        forecasts.append(torch.lerp(local[:,t],shadow[:,t],confidence))
        decisions.append(allowed)

        l=(raw[:,t]-local[:,t])/scale
        s=(raw[:,t]-shadow[:,t])/scale
        local_loss=l.square()
        shadow_loss=s.square()
        relative_gain=(local_loss-shadow_loss)/(local_loss+1.)
        reward=(relative_gain-.10).clamp(-1.,1.)
        history[t%window]=torch.where(visible[:,t]&active,reward,torch.zeros_like(reward))
        revoked=active&((history.sum(0)<-1.15)|((history<-.3).sum(0)>=2))
        new=proposal[:,t]>=0
        opened=torch.where(revoked,torch.full_like(opened,-1),opened)
        opened=torch.where(new,torch.full_like(opened,t),opened)
        history=torch.where((new|revoked).unsqueeze(0),torch.zeros_like(history),history)
    return ChannelSelection(torch.stack(forecasts,1),torch.stack(decisions,1))
