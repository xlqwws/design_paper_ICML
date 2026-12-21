"""Channel-isolated expansion diagnostics, and a separate frozen GPU acceptance run."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch

from accumulating_liquid_data import paired,synthetic
from dlvae_icml.channel_rollback_gate import accept_expansion,independent_recovery
from dlvae_icml.joint_rollback import RollbackPlan,observe_reversals
from dlvae_icml.qualified_rollback import select_forecast,track_recovery
from dlvae_icml.reversible_liquid import FeedbackQuarantine
from qualified_cases import synthetic_holdout
from rollback_forecast import gated_host
from run_accumulating_liquid import factory
from run_qualified_rollback import (CONTROLS,DOMAINS,METHODS,METRICS,branch_proposals,
                                   exact_code,masks,pack,root_for,samples,score)
from run_reversible_liquid import file_hash,host_factory,json_write


HOLDOUT_SEED=7109431
RUN_ID='channel-rollback-20261211-c'
DEV=('full','isolate_channel','short_history','no_verify','advance_return','local','channel_gate')
SYNTHETIC_METHODS=('qualified','no_extended','legacy',*CONTROLS,'no_verify','no_local','channel_gate')


def code_fingerprint():
    p=Path(__file__).resolve()
    return {**exact_code(),p.name:file_hash(p),
            'channel_rollback_gate.py':file_hash(p.parents[1]/'src/dlvae_icml/channel_rollback_gate.py')}


def frozen_inputs(args):
    hostnames=('transformer','ridge')
    for domain in args.domains:
        root=root_for(args.prior,domain)
        parent=root/'seal.json'
        prior=json.loads(parent.read_text(encoding='utf-8'))
        prior['weights']={n:w for n,w in prior['weights'].items() if any(
            n.startswith(h+'_') or n.startswith('host_'+h+'_') for h in hostnames)}
        for n,w in prior['weights'].items():
            candidate=root/'weights'/n
            actual=candidate if candidate.is_file() else Path(w['path'])
            assert file_hash(actual)==w['sha']
            w['path']=str(actual.resolve())
        yield domain,dict(model=prior,hosts=hostnames,parent_seal=file_hash(parent))


def isolated_shadow(host,core,gate,sample,plan,local):
    """Every shadow writes one channel and can publish only that channel."""
    stream,release,channel=torch.where(plan.start>=0)
    if not len(stream):
        return local
    length=sample.gap.size(1)
    t=torch.arange(length,device=local.device)
    c=torch.arange(local.size(-1),device=local.device)
    slots=torch.full_like(plan.start,-1)
    slots[stream,release,channel]=torch.arange(len(stream),device=local.device)
    last=slots.cummax(1).values
    last=torch.cat((torch.full_like(last[:,:1],-1),last[:,:-1]),dim=1)
    predictions=[]
    batch=max(1,min(192,24000//length))
    for i in range(0,len(stream),batch):
        cut=slice(i,i+batch)
        b,r,j=stream[cut],release[cut],channel[cut]
        seq=sample.take(b)
        start=plan.start[b,r,j]
        active=(t[None]>=start[:,None])&(t[None]<r[:,None])
        edit=active.unsqueeze(-1)&(c[None,None]==j[:,None,None])&seq.visible
        phase=(t[None]-start[:,None]+1).to(local.dtype)/(r-start+1)[:,None].to(local.dtype)
        replacement=torch.lerp(plan.anchor[b,r,j,None],plan.endpoint[b,r,j,None],phase)
        revised=torch.where(edit,replacement.unsqueeze(-1),seq.obs)
        base=gated_host(host,gate,seq._replace(obs=revised))
        delta,_=core(seq.obs-base,seq.gap,seq.visible&~edit)
        pred=base+delta
        predictions.append(pred[torch.arange(len(b),device=local.device),:,j])
    result=torch.cat(predictions)[last.clamp_min(0),t[None,:,None]]
    return torch.where(last>=0,result,local)


def early_proposal(plan,seq,age,duration):
    """Development only: move a delayed near-return proposal to the known boundary."""
    eligible=((age>duration[:,None])&(age<=duration[:,None]+5)).unsqueeze(-1)
    b,t,c=plan.start.shape
    clock=torch.arange(t,device=age.device)[None,:,None]
    candidate=(plan.start>=0)&eligible
    late=torch.where(candidate,clock,t).amin(1)
    returned=(age==duration[:,None]).to(torch.long).argmax(1)
    batch,channel=torch.where((late<t)&seq.visible[torch.arange(b,device=age.device),returned])
    start=plan.start.clone(); anchor=plan.anchor.clone(); endpoint=plan.endpoint.clone()
    later=late[batch,channel]; now=returned[batch]
    start[batch,now,channel]=torch.minimum(plan.start[batch,later,channel],now-1)
    anchor[batch,now,channel]=plan.anchor[batch,later,channel]
    endpoint[batch,now,channel]=seq.obs[batch,now,channel]
    start[batch,later,channel]=-1
    return RollbackPlan(start,anchor,endpoint)


def fresh_synthetic():
    base=synthetic(512,HOLDOUT_SEED,'stationary')
    cases=paired(base,HOLDOUT_SEED+1)
    return {key:(x,age,torch.full((len(age),),-1 if key=='jump' else int(key[5:]),dtype=torch.int32))
            for key,(x,age) in cases.items() if key in ('jump','fault3','fault8','fault16')},dict(seed=HOLDOUT_SEED)


def run_methods(args,domain,host,gate,models,scale,prior,seq,age,d):
    core=models['accumulating'].core
    obs,visible,gap=seq.obs,seq.visible,seq.gap
    base=gated_host(host,gate,seq)
    residual=obs-base
    stable=base+models['accumulating'](residual,visible,gap)
    local_evidence=track_recovery(obs,visible,gap,scale,False,48)
    local_shadow=branch_proposals(host,core,gate,seq,local_evidence.plan,stable)
    local=select_forecast(obs,visible,stable,local_shadow,local_evidence,scale)
    expansion=independent_recovery(obs,visible,gap,scale)
    isolated=isolated_shadow(host,core,gate,seq,expansion,local)
    chosen=accept_expansion(obs,visible,local,isolated,expansion.start,scale)
    choice=torch.where(chosen.accepted,torch.zeros_like(expansion.start),-1)
    result={'channel_gate':(chosen.forecast,choice)}
    if domain!='synthetic' and not args.development:
        return result
    full=track_recovery(obs,visible,gap,scale,True,48)
    replay=branch_proposals(host,core,gate,seq,full.plan,stable)
    full_score=select_forecast(obs,visible,stable,replay,full,scale)
    no_verify=select_forecast(obs,visible,stable,replay,full,scale,False)
    if args.development:
        t=torch.arange(seq.gap.size(1),device=obs.device)[None,:,None]
        shortened=full.plan._replace(start=torch.where(full.plan.start>=0,torch.maximum(full.plan.start,t-12),-1))
        advanced=early_proposal(full.plan,seq,age,d)
        isolated_full=isolated_shadow(host,core,gate,seq,full.plan,stable)
        result.update({'full':(full_score,full.plan.start),'no_verify':(no_verify,full.plan.start),
                       'local':(local,local_evidence.plan.start),
                       'isolate_channel':(select_forecast(obs,visible,stable,isolated_full,full,scale),full.plan.start)})
        for key,plan in [('short_history',shortened),('advance_return',advanced)]:
            pred=branch_proposals(host,core,gate,seq,plan,stable)
            estimated=select_forecast(obs,visible,stable,pred,full._replace(plan=plan),scale)
            result[key]=(estimated,plan.start)
        return result
    legacy=observe_reversals(obs,visible,gap,scale,prior['min_jump'],prior['max_history'])
    result.update({'qualified':(full_score,full.plan.start),'no_extended':(local,local_evidence.plan.start),
                   'legacy':(branch_proposals(host,core,gate,seq,legacy,stable,True),legacy.start),
                   'no_verify':(no_verify,full.plan.start),
                   'no_local':(select_forecast(obs,visible,stable,replay,full,scale,True,False),full.plan.start)})
    empty=torch.full_like(legacy.start,-1)
    result.update({k:(base+net(residual,visible,gap),empty) for k,net in models.items()})
    return result


@torch.no_grad()
def evaluate(args):
    path=args.out/'seal.json'
    seal=json.loads(path.read_text(encoding='utf-8'))
    assert seal['code']==code_fingerprint()
    torch._C._jit_set_nvfuser_enabled(False)
    for site,group in seal['groups'].items():
        root=args.out/site; root.mkdir(exist_ok=True)
        ledger=root/'test_ledger.json'
        if ledger.exists():
            old=json.loads(ledger.read_text(encoding='utf-8'))
            assert old['seal']==file_hash(path) and all(file_hash(root/n)==h for n,h in old['outputs'].items())
            continue
        if args.development:
            d,m=synthetic_holdout()
            cases={k:d[k] for k in ('fault8','fault16','ramp','volatility','partial_return')}
        else:
            cases,m=fresh_synthetic() if site=='synthetic' else samples(args,site)
        prepared=list(pack(cases))
        prior=group['model']
        scale=torch.tensor(prior['scale'],device='cuda')
        gate=FeedbackQuarantine(4,prior['feedback']).cuda().eval()
        hashes={}
        for h in group['hosts']:
            for seed in prior['seeds']:
                started=time.perf_counter()
                host=host_factory(h).cuda().eval()
                entries=('accumulating',) if args.development or site!='synthetic' else CONTROLS
                models={k:factory(k).cuda().eval() for k in entries}
                for n,model in [(f'host_{h}_{seed}.pt',host),*[(f'{h}_{k}_{seed}.pt',v) for k,v in models.items()]]:
                    f=prior['weights'][n]
                    assert file_hash(Path(f['path']))==f['sha']
                    model.load_state_dict(torch.load(f['path'],map_location='cpu'))
                results=defaultdict(dict)
                for names,cuts,series,ages,ds in prepared:
                    records=defaultdict(list)
                    for i in range(0,len(series.gap),192):
                        sl=slice(i,i+192)
                        seq=series.take(sl).to('cuda'); age=ages[sl].cuda(); dur=ds[sl].cuda()
                        definition=masks(seq,age,dur,site!='synthetic')
                        for name,(prediction,choice) in run_methods(args,site,host,gate,models,scale,prior,seq,age,dur).items():
                            records[name].append(score(prediction,seq,definition,choice,age,dur))
                    for name,arrays in records.items():
                        results[name].update(zip(names,np.split(np.concatenate(arrays),cuts)))
                for method,rows in results.items():
                    target=root/f'{h}_{method}_{seed}.npz'
                    np.savez_compressed(target,**rows)
                    hashes[target.name]=file_hash(target)
                print(RUN_ID,site,h,seed,round(time.perf_counter()-started,1),flush=True)
        json_write(ledger,dict(source=m,seal=file_hash(path),outputs=hashes))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prior',type=Path,required=True)
    p.add_argument('--skab',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--domains',nargs='+',choices=DOMAINS,default=DOMAINS)
    p.add_argument('--development',action='store_true')
    p.add_argument('--phase',choices=('freeze','evaluate','both'),default='both')
    a=p.parse_args()
    if a.development and a.domains!=['synthetic']:
        raise ValueError('Development interventions are only allowed on the existing synthetic data')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    a.out.mkdir(parents=True,exist_ok=True)
    if a.phase!='evaluate':
        path=a.out/'seal.json'
        if path.exists():
            raise FileExistsError(path)
        json_write(path,dict(run_id=RUN_ID,development=a.development,code=code_fingerprint(),
                             groups=dict(frozen_inputs(a)),metrics=METRICS,seed=HOLDOUT_SEED,
                             window=4,horizon=48,same_channel_min_wins=2,
                             synthetic_methods=DEV if a.development else SYNTHETIC_METHODS,
                             physical_methods=('channel_gate',),device=torch.cuda.get_device_name(),torch=torch.__version__))
    if a.phase!='freeze':
        assert json.loads((a.out/'seal.json').read_text(encoding='utf-8'))['development']==a.development
        evaluate(a)


if __name__=='__main__':
    main()
