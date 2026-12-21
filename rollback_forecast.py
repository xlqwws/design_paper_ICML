"""GPU bounded-window replay for frozen hosts, with explicit causal ablations."""
import torch

from dlvae_icml.joint_rollback import RollbackPlan


def gated_host(host,gate,sequence):
    received,_=gate(sequence.obs,sequence.gap,sequence.visible)
    gated=sequence._replace(obs=received)
    if received.size(1)<=32:
        return host(gated)[0]
    start=host(type(gated)(*(x[:,:32] for x in gated)))[0]
    b,length,_=received.shape
    # Fixed 32-record receptive field for every forecast after the initial
    # prefix. The feedback gate and adaptation state still span the event.
    epi=torch.arange(b,device=received.device).repeat_interleave(length-32)
    end=torch.arange(32,length,device=received.device).repeat(b)
    access=torch.arange(-31,1,device=received.device)
    later=[]
    for k in range(0,len(epi),384):
        e=epi[k:k+384]; t=end[k:k+384,None]+access[None]
        pack=type(gated)(*(x[e[:,None],t] for x in gated))
        later.append(host(pack)[0][:,-1])
    return torch.cat((start,torch.cat(later,0).reshape(b,length-32,-1)),dim=1)


@torch.no_grad()
def forecast(host,core,gate,sample,plan,kind,initial_base=None):
    """The forecast at a reversal time is issued before that reversal is read.

    Later base forecasts are recomputed with the revised history. The state's
    replay omits revised pseudo-observations. The operational detector and all
    three ablations use the same precomputed causal RollbackPlan.
    """
    edit_host=kind in ('host','joint')
    edit_state=kind in ('state','joint')
    raw=sample.obs
    valid=sample.visible
    gap=sample.gap
    base=gated_host(host,gate,sample) if initial_base is None else initial_base.clone()
    host_history=raw.clone()
    excluded=torch.zeros_like(valid)
    received=raw-base
    issued=base+core(received,gap,valid)[0]
    revisions=torch.zeros_like(raw[:,:,0],dtype=torch.int32)
    if not (edit_host or edit_state):
        return issued,revisions
    t=torch.arange(raw.size(1),device=raw.device)
    flags=(plan.start>=0).any(-1)
    slots=torch.where(flags,t.unsqueeze(0),torch.full_like(flags,raw.size(1),dtype=torch.long))
    slots=slots.sort(1).values
    # Streams are independent. Replay each stream's k-th revision concurrently,
    # even when the confirmation times differ across streams.
    rounds=int(flags.sum(1).max())
    for index in range(rounds):
        selected=torch.nonzero(slots[:,index]<raw.size(1),as_tuple=False).flatten()
        release=slots[selected,index]
        starts=plan.start[selected,release].unsqueeze(1)
        clock=t.view(1,-1,1)
        stop=release.view(-1,1,1)
        after=clock>stop
        history=host_history[selected]
        changed=(starts>=0)&(clock>=starts)&(clock<stop)&valid[selected]
        phase=(clock-starts+1).to(raw.dtype)/(stop-starts+1).clamp_min(1).to(raw.dtype)
        left=plan.anchor[selected,release].unsqueeze(1)
        right=plan.endpoint[selected,release].unsqueeze(1)
        rev=torch.where(changed,torch.lerp(left,right,phase),history)
        revisions[selected,release]=changed.sum((1,2)).to(torch.int32)
        if edit_host:
            host_history[selected]=rev
            updated=gated_host(host,gate,sample.take(selected)._replace(obs=rev))
            base[selected]=updated
            # In the host-only ablation the adapter must retain the exact
            # already-consumed residual trajectory through the current sample.
            received[selected]=torch.where(after,raw[selected]-updated,received[selected])
        if edit_state:
            excluded[selected]|=changed
            received[selected]=raw[selected]-base[selected]
        predicted,_=core(received[selected],gap[selected],valid[selected]&~excluded[selected])
        # Freeze all forecasts already issued, including the one at t. Later
        # recomputations may replace only forecasts after their own trigger.
        issued[selected]=torch.where(after,base[selected]+predicted,issued[selected])
    return issued,revisions


def oracle_plan(sample,ages,durations):
    """Boundary transplant experiment only. Never used by a deployable method."""
    n,t,c=sample.obs.shape
    age=torch.arange(t,device=sample.obs.device).unsqueeze(0)
    start=age-ages
    returned=(ages==durations.unsqueeze(1))&(durations.unsqueeze(1)>0)
    idx=(start-1).clamp(0,t-1).unsqueeze(-1).expand(n,t,c)
    left=sample.obs.gather(1,idx)
    available=sample.visible.gather(1,idx)&sample.visible
    trigger=returned.unsqueeze(-1)&available
    new_start=torch.where(trigger,start.unsqueeze(-1).expand(n,t,c),torch.full_like(idx,-1))
    return RollbackPlan(new_start,left,sample.obs)
