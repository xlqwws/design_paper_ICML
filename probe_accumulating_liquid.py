"""Mechanism audit on matched continuations and episode-level false commitments."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from accumulating_liquid_data import LENGTHS,tests
from dlvae_icml.reversible_liquid import FeedbackQuarantine
from run_accumulating_liquid import factory, guarded_cache, host_factory, soften
from summarize_reversible_liquid import bootstrap_weights,interval,resample


@torch.no_grad()
def trace(core,cache,age,duration,offset):
    dev=cache.gap.device
    age=age.to(dev).unsqueeze(-1)
    active=(age>=0)&(age<duration) if duration>0 else age>=0
    offset=offset.to(dev)
    trial=torch.zeros(cache.gap.size(0),dtype=torch.bool,device=dev)
    lease,arch,revoke,revocable=[torch.zeros_like(trial) for _ in range(4)]
    state=core.initial_state(cache.residual[:,0])
    forecasts=[]
    for t in range(cache.gap.size(1)):
        dt=cache.gap[:,t]
        pred,prior=core.advance(dt,state)
        state,flag=core.assimilate(prior,cache.residual[:,t],cache.visible[:,t],dt)
        delta=offset[:,t]
        aligned = (state.proposal*delta > .22*delta.square())
        active_now = active[:,t]
        trial |= (active_now & aligned & (state.mass>.12)).any(-1)
        lease |= (active_now & aligned & (state.lease>.10)).any(-1)
        archive_change=state.anchor-prior.anchor
        arch |= (active_now & flag.archived & (archive_change*delta>.22*delta.square())).any(-1)
        if duration>0:
            returning=age[:,t]==duration
            old=(prior.proposal*delta > .22*delta.square()) & (prior.support>0.)
            revocable |= (returning & old & cache.visible[:,t]).any(-1)
            revoke |= (returning & old & flag.revoked).any(-1)
        forecasts.append(pred)
    return torch.stack((trial,lease,arch,revoke,revocable),dim=-1).cpu().numpy(),torch.stack(forecasts,1)


def rates(episodes):
    x=np.stack(episodes).astype(float)
    draws=bootstrap_weights(x.shape[:2],354861)
    sampled=resample(x,draws)
    center=x.sum(axis=(0,1))
    columns={}
    for i,key in enumerate(('trial','lease','archive')):
        columns[key]=dict(rate=float(center[i]/(x.shape[0]*x.shape[1])),
                          ci=interval(sampled[:,i]/(x.shape[0]*x.shape[1])))
    if center[4]>0:
        columns['revoke_first']=dict(rate=float(center[3]/center[4]),
                                     ci=interval(sampled[:,3]/np.maximum(sampled[:,4],1.)))
    return columns


@torch.no_grad()
def probe(root,prev):
    f=json.loads((root/'seal.json').read_text(encoding='utf-8'))
    data,_=tests('synthetic',None,None)
    jump,age=data['jump']
    base,_=data['stationary']
    off=(jump.target-base.target).masked_fill(age.unsqueeze(-1)<0,0.)
    # Causal RMSE floor when the two continuations are equally probable.
    lower={}
    for length in LENGTHS:
        mask=(age>=1)&(age<=length)
        lower[str(length)] = float(off[mask].square().mean().sqrt()/2.)
    save={'prefix_rmse_lower':lower,'methods':{}}
    gate=FeedbackQuarantine(4,.70).cuda()
    keys=('jump',*['fault'+str(d) for d in LENGTHS])
    gated={k:soften(data[k][0],gate) for k in keys}
    for host in f['hosts']:
        counters={m:{k:[] for k in keys} for m in ('accumulating','early_lease','no_revoke')}
        identical=0.
        numeric_drift=0.
        for seed in f['seeds']:
            net=host_factory(host).cuda()
            net.load_state_dict(torch.load(prev/f'host_{host}_{seed}.pt',map_location='cpu'))
            cache={k:guarded_cache(net,data[k][0],gated[k]) for k in keys}
            for method in counters:
                adapt=factory(method).cuda().eval()
                adapt.load_state_dict(torch.load(root/f'{host}_{method}_{seed}.pt',map_location='cpu'))
                forecasts={}
                for k in keys:
                    d=-1 if k=='jump' else int(k[5:])
                    c=cache[k]
                    used=c
                    if d>0:
                        # GPU fusion can round equal observed prefixes slightly
                        # differently in separate calls. For the mechanism-only
                        # counterfactual, compute the shared residual only once.
                        mask=(age<d).cuda().unsqueeze(-1).expand_as(c.residual)
                        drift=float((c.residual-cache['jump'].residual).abs()[mask].max())
                        assert drift<1.e-5,(host,d,drift)
                        numeric_drift=max(numeric_drift,drift)
                        used=c._replace(residual=torch.where(mask,cache['jump'].residual,c.residual))
                    stats,pred=trace(adapt.core,used,age,d,off)
                    counters[method][k].append(stats)
                    forecasts[k]=pred+data[k][0].target.cuda()-c.truth
                for d in LENGTHS:
                    delta=(forecasts['jump']-forecasts['fault'+str(d)]).abs()
                    m=(age<=d).cuda()
                    discrepancy=float(delta[m].max())
                    assert discrepancy < 1.e-5,(host,method,d,discrepancy)
                    identical=max(identical,discrepancy)
        save['methods'][host]={'prefix_max_diff':identical,'gpu_residual_roundoff':numeric_drift,
                               'conditions':{m:{k:rates(v) for k,v in a.items()} for m,a in counters.items()}}
    return save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frozen',type=Path,required=True)
    p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    info=probe(a.frozen,a.previous)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'mechanism.json').write_text(json.dumps(info,indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    main()
