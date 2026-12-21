"""Freeze previous weights, then compare qualified rollback with shared-gate controls."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from dlvae_icml.joint_rollback import observe_reversals
from dlvae_icml.qualified_rollback import select_forecast, track_recovery
from dlvae_icml.reversible_liquid import FeedbackQuarantine
from prepare_real_rollback import make_target
from qualified_cases import skab_holdout, synthetic_holdout
from rollback_forecast import gated_host
from run_accumulating_liquid import factory, metric_masks
from run_dual_evidence_liquid import concat
from run_reversible_liquid import file_hash, host_factory, json_write


DOMAINS = ('synthetic','skab','sandy','pioneer','H1160116','H1160117','H1160119')
CONTROLS = ('accumulating','joint_gru','bocpd_joint','imm')
METHODS = ('qualified','no_verify','no_extended','no_local','legacy',*CONTROLS)
METRICS = ('overall','early5','recovery5','pre_event')


def root_for(prior, domain):
    if domain.startswith('H'):
        return prior/'frozen'/'herbert'/domain
    return prior/'frozen'/('synthetic' if domain=='skab' else domain)


def exact_code():
    script = Path(__file__).resolve()
    core = script.parents[1]/'src/dlvae_icml/qualified_rollback.py'
    if not core.exists():
        raise FileNotFoundError(core)
    return {p.name:file_hash(p) for p in (script,core,script.parent/'qualified_cases.py')}


def freeze(args):
    path=args.out/'seal.json'
    if path.exists():
        raise FileExistsError(path)
    groups={}
    for domain in args.domains:
        folder=root_for(args.prior,domain)
        seal=folder/'seal.json'
        parent=json.loads(seal.read_text(encoding='utf-8'))
        hosts=[h for h in args.hosts if h in parent['hosts']]
        assert hosts
        parent['weights']={n:w for n,w in parent['weights'].items()
                           if any(n.startswith(h+'_') or n.startswith('host_'+h+'_') for h in hosts)}
        for name,w in parent['weights'].items():
            bundled=folder/'weights'/name
            actual=bundled if bundled.exists() else Path(w['path'])
            assert file_hash(actual)==w['sha']
            w['path']=str(actual.resolve())
        groups[domain]=dict(model=parent,parent_seal=file_hash(seal),hosts=hosts)
    json_write(path,dict(groups=groups,code=exact_code(),controls=CONTROLS,methods=METHODS,metrics=METRICS,
                         replay_horizon=48,skab_warmup=96,device=torch.cuda.get_device_name(),torch=torch.__version__))


def samples(args,domain):
    if domain=='synthetic':
        return synthetic_holdout()
    if domain=='skab':
        return skab_holdout(args.skab)
    fit=args.prior/'weights'/('herbert' if domain.startswith('H') else domain)
    return make_target(args.prior/'data',fit,domain)


def pack(cases):
    groups=defaultdict(list)
    for name,(seq,age,duration) in cases.items():
        size=age.shape[1]
        limit=size if size<=32 else ((size+127)//128)*128
        padded=[]
        for item in seq:
            tail=torch.zeros((len(item),limit-size,*item.shape[2:]),dtype=item.dtype)
            padded.append(torch.cat((item,tail),dim=1))
        age=torch.cat((age,torch.full((len(age),limit-size),10000,dtype=age.dtype)),1)
        groups[limit].append((name,type(seq)(*padded),age,duration))
    for items in groups.values():
        names,seqs,ages,durations=zip(*items)
        cuts=np.cumsum([len(x) for x in ages])[:-1]
        yield names,cuts,concat(seqs),torch.cat(ages),torch.cat(durations)


def masks(seq,age,duration,real):
    v=seq.valid & (torch.arange(seq.gap.size(1),device=age.device)[None,:,None]>=2)
    general=metric_masks(age,duration,v)
    recovery=seq.shift&v if real else general[3]
    return v,general[1],recovery,((age<0).unsqueeze(-1)&v)


def branch_proposals(host,core,gate,sample,plan,stable,cumulative=False):
    """Batch independent snapshots. Only the legacy comparator accumulates edits."""
    any_channel=(plan.start>=0).any(-1)
    if not any_channel.any():
        return stable
    t=torch.arange(sample.gap.size(1),device=stable.device)
    stream,release=torch.where(any_channel)
    slots=torch.full_like(any_channel,-1,dtype=torch.long)
    slots[stream,release]=torch.arange(len(stream),device=t.device)
    last=slots.cummax(1).values
    last=torch.cat((torch.full_like(last[:,:1],-1),last[:,:-1]),dim=1)
    ends=release[:,None,None]
    starts=plan.start[stream,release,None,:]
    clock=t[None,:,None]
    present=sample.visible[stream]
    changed=(starts>=0)&(clock>=starts)&(clock<ends)&present
    phase=(clock-starts+1).to(stable.dtype)/(ends-starts+1).clamp_min(1).to(stable.dtype)
    corrected=torch.lerp(plan.anchor[stream,release,None,:],plan.endpoint[stream,release,None,:],phase)
    if cumulative:
        history=sample.obs.clone()
        excluded=torch.zeros_like(sample.visible)
        corrected_snapshots=[]
        excluded_snapshots=[]
        # Snapshot creation performs no recurrent scans; the resulting batches
        # below do the expensive common host and state calculations once.
        for i,b in enumerate(stream.tolist()):
            history[b]=torch.where(changed[i],corrected[i],history[b])
            excluded[b]|=changed[i]
            corrected_snapshots.append(history[b].clone())
            excluded_snapshots.append(excluded[b].clone())
        histories=torch.stack(corrected_snapshots)
        ignore=torch.stack(excluded_snapshots)
    else:
        histories=torch.where(changed,corrected,sample.obs[stream])
        ignore=changed
    batch=max(1,min(192,24000//len(t)))
    alternatives=[]
    for i in range(0,len(stream),batch):
        cut=slice(i,i+batch)
        branch=sample.take(stream[cut])
        result=gated_host(host,gate,branch._replace(obs=histories[cut]))
        state,_=core(branch.obs-result,branch.gap,branch.visible&~ignore[cut])
        alternatives.append(result+state)
    predictions=torch.cat(alternatives)[last.clamp_min(0),t[None]]
    return torch.where((last>=0).unsqueeze(-1),predictions,stable)


def score(prediction,seq,defined,plans,age,duration):
    squared=(prediction-seq.target).square()
    metrics=[]
    for mask in defined:
        metrics.extend(((squared*mask).sum((1,2)),mask.sum((1,2))))
    proposals=(plans>=0).any(2)
    recovered=defined[2].any(2)
    first=torch.where(recovered,age,10000).amin(1,keepdim=True)
    near=proposals & (age>=duration[:,None]-2) & (age<first)
    metrics.extend((proposals.sum(1), (proposals & (age<0)).sum(1),near.any(1)))
    return torch.stack(metrics,1).cpu().numpy()


@torch.no_grad()
def evaluate(args):
    seal_file=args.out/'seal.json'
    sealed=json.loads(seal_file.read_text(encoding='utf-8'))
    assert sealed['code']==exact_code()
    torch._C._jit_set_nvfuser_enabled(False)
    for domain,record in sealed['groups'].items():
        out=args.out/domain
        out.mkdir(exist_ok=True)
        ledger=out/'test_ledger.json'
        if ledger.exists():
            check=json.loads(ledger.read_text(encoding='utf-8'))
            if file_hash(seal_file)!=check['seal'] or any(file_hash(out/p)!=h for p,h in check['outputs'].items()):
                raise ValueError(f'Existing ledger changed for {domain}')
            continue
        prior=record['model']
        cases,meta=samples(args,domain)
        packs=list(pack(cases))
        scale=torch.tensor(prior['scale'],device='cuda')
        gate=FeedbackQuarantine(4,prior['feedback']).cuda().eval()
        weights=prior['weights']
        for name,w in weights.items():
            if file_hash(Path(w['path']))!=w['sha']:
                raise ValueError(f'Frozen weight changed: {name}')
        audit={}
        for h in record['hosts']:
            for seed in prior['seeds']:
                started=time.perf_counter()
                host=host_factory(h).cuda().eval()
                host.load_state_dict(torch.load(weights[f'host_{h}_{seed}.pt']['path'],map_location='cpu'))
                models={}
                for method in CONTROLS:
                    net=factory(method).cuda().eval()
                    net.load_state_dict(torch.load(weights[f'{h}_{method}_{seed}.pt']['path'],map_location='cpu'))
                    models[method]=net
                rows={m:{} for m in METHODS}
                for names,cuts,series,ages,ds in packs:
                    collected=defaultdict(list)
                    for i in range(0,len(series.gap),192):
                        sl=slice(i,i+192)
                        seq=series.take(sl).to('cuda'); age=ages[sl].cuda(); duration=ds[sl].cuda()
                        defined=masks(seq,age,duration,domain!='synthetic')
                        core=models['accumulating'].core
                        obs,visible,gap=seq.obs,seq.visible,seq.gap
                        base=gated_host(host,gate,seq)
                        residual=obs-base
                        stable=base+models['accumulating'](residual,visible,gap)
                        legacy=observe_reversals(obs,visible,gap,scale,prior['min_jump'],
                                                 768 if domain=='skab' else prior['max_history'])
                        original=branch_proposals(host,core,gate,seq,legacy,stable,True)
                        full=track_recovery(obs,visible,gap,scale,True,sealed['replay_horizon'])
                        narrow=track_recovery(obs,visible,gap,scale,False,sealed['replay_horizon'])
                        proposed=branch_proposals(host,core,gate,seq,full.plan,stable)
                        narrow_proposed=branch_proposals(host,core,gate,seq,narrow.plan,stable)
                        predict={'qualified':(select_forecast(obs,visible,stable,proposed,full,scale),full.plan.start),
                                 'no_verify':(select_forecast(obs,visible,stable,proposed,full,scale,False),full.plan.start),
                                 'no_extended':(select_forecast(obs,visible,stable,narrow_proposed,narrow,scale),narrow.plan.start),
                                 'no_local':(select_forecast(obs,visible,stable,proposed,full,scale,True,False),full.plan.start),
                                 'legacy':(original,legacy.start)}
                        empty=torch.full_like(legacy.start,-1)
                        predict.update({m:(base+net(residual,visible,gap),empty) for m,net in models.items()})
                        for method,(pred,revision) in predict.items():
                            collected[method].append(score(pred,seq,defined,revision,age,duration))
                    for method,v in collected.items():
                        rows[method].update(zip(names,np.split(np.concatenate(v),cuts)))
                for method,values in rows.items():
                    path=out/f'{h}_{method}_{seed}.npz'
                    np.savez_compressed(path,**values)
                    audit[path.name]=file_hash(path)
                print(domain,h,seed,round(time.perf_counter()-started,1),flush=True)
        json_write(ledger,dict(seal=file_hash(seal_file),source=meta,outputs=audit))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior',type=Path,required=True)
    parser.add_argument('--skab',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--domains',nargs='+',choices=DOMAINS,default=DOMAINS)
    parser.add_argument('--hosts',nargs='+',choices=('transformer','cvae','tcn','ridge'),default=('transformer','ridge'))
    parser.add_argument('--phase',choices=('fit','test','both'),default='both')
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    args.out.mkdir(parents=True,exist_ok=True)
    if args.phase!='test':
        freeze(args)
    if args.phase!='fit':
        evaluate(args)


if __name__=='__main__':
    main()
