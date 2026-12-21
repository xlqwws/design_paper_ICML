"""Common gated feedback, source-only selection and independent frozen rollouts."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from accumulating_liquid_data import concat, file_hash, source_data, tests
from dlvae_icml.accumulating_liquid import AccumulatingLiquid
from dlvae_icml.reversible_liquid import FeedbackQuarantine
from liquid_filter_baselines import DSMBOCPD, IMM, candidates
from run_quarantined_feedback import guarded_cache, soften
from run_reversible_liquid import adapter_factory, host_factory, json_write, save_weights


HOSTS = ('transformer','cvae','tcn','ridge')
VARIANTS = ('accumulating','no_fast','no_revoke','early_lease')
CLASSICAL = ('bocpd','imm','bocpd_joint')
METHODS = (*VARIANTS,'reversible','joint_gru','instant','bocpd','imm')
FIELDS = ('overall','early5','during','recovery5','age1','age2','age3','age4','age5','next1')


class AccumulationAdapter(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.core=AccumulatingLiquid(4,name)

    def forward(self,y,m,dt):
        return self.core(y,dt,m)[0]


def factory(name,config=None):
    if name in VARIANTS:
        return AccumulationAdapter(name)
    if name in ('bocpd','bocpd_joint'):
        return DSMBOCPD(config,joint=name=='bocpd_joint') if config is not None else DSMBOCPD(joint=name=='bocpd_joint')
    if name=='imm':
        return IMM(config) if config is not None else IMM()
    return adapter_factory(name)


def prediction(net,s):
    return net(s.residual,s.visible,s.gap)


@torch.no_grad()
def eval_source(net,val):
    total = val.truth.new_zeros((4,))
    for i in range(0,len(val.gap),288):
        b=val.take(slice(i,i+288))
        err=(prediction(net,b)-b.truth).square()
        event=b.valid&b.event
        total+=torch.stack(((err*b.valid).sum(),b.valid.sum(),(err*event).sum(),event.sum()))
    return float(.50*(total[0]/total[1]).sqrt()+.50*(total[2]/total[3]).sqrt())


def fit_adapter(method,seed,train,val,steps):
    torch.manual_seed(seed)
    rng=np.random.default_rng(81151+seed)
    if method in CLASSICAL:
        # Common fixed source subset keeps grid calibration reproducible and quick.
        ref=val.take(rng.choice(len(val.gap),min(512,len(val.gap)),replace=False))
        trace=[dict(config=c,objective=eval_source(factory(method,c).cuda(),ref)) for c in candidates(method)]
        best=min(trace,key=lambda s:s['objective'])
        return factory(method,best['config']).cuda(),trace
    net=factory(method).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.008,weight_decay=.00015)
    trace=[]
    best,state=float('inf'),None
    for i in range(1,steps+1):
        b=train.take(rng.integers(len(train.gap),size=52))
        err=(prediction(net,b)-b.truth).square()
        w=b.valid*(1.+1.5*b.event+1.0*b.spike)
        loss=(err*w).sum()/w.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if i==1 or i%max(1,steps//3)==0 or i==steps:
            score=eval_source(net,val)
            trace.append(dict(step=i,objective=score))
            if score<best:
                best=score
                state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(state)
    return net,trace


def source_fit(args,root,prior):
    old=json.loads((prior/'seal.json').read_text(encoding='utf-8'))
    tr,va,meta=source_data(args.dataset,args.beijing)
    feedback=FeedbackQuarantine(4,.70).cuda()
    tr_g,va_g=soften(tr,feedback),soften(va,feedback)
    saved={}
    for host in args.hosts:
        for seed in args.seeds:
            w=prior/f'host_{host}_{seed}.pt'
            digest=file_hash(w)
            if digest!=old['weights'][w.name]['sha']:
                raise ValueError(f'Host checksum mismatch {w}')
            h=host_factory(host).cuda()
            h.load_state_dict(torch.load(w,map_location='cpu'))
            a=guarded_cache(h,tr,tr_g); b=guarded_cache(h,va,va_g)
            saved[w.name]=dict(sha=digest,external=True)
            for m in args.methods:
                start=time.perf_counter()
                net,trace=fit_adapter(m,seed,a,b,args.steps)
                f=root/f'{host}_{m}_{seed}.pt'
                saved[f.name]=dict(sha=save_weights(net,f),trace=trace,params=sum(p.numel() for p in net.parameters()))
                print(args.dataset,host,m,seed,round(time.perf_counter()-start,1),trace[-1]['objective'],flush=True)
    json_write(root/'seal.json',dict(weights=saved,hosts=args.hosts,seeds=args.seeds,methods=args.methods,
                                     source=meta,steps=args.steps,device=torch.cuda.get_device_name(),torch=torch.__version__,
                                     feedback=.70,base_seal=file_hash(prior/'seal.json'),
                                     architecture=file_hash(Path(__file__).parent.parent/'src/dlvae_icml/accumulating_liquid.py')))


def duration(case):
    if 'fault' in case:
        return int(case.rsplit('fault',1)[-1])
    return -1 if case.endswith('jump') else 0


def metric_masks(age,d,valid):
    x=age.unsqueeze(-1)
    length=d[:,None,None]
    early=(length<0)&(x>=1)&(x<=5)
    during=(length>0)&(x>=1)&(x<=length)
    recovered=(length>0)&(x>length)&(x<=length+5)
    return [valid,valid&early,valid&during,valid&recovered,
            *[valid&(x==i)&(length!=0) for i in range(1,6)],valid&recovered&(x==length+1)]


@torch.no_grad()
def score(net,cache,age,durations,chunk=512):
    collected=[]
    for i in range(0,len(cache.gap),chunk):
        s=cache.take(slice(i,i+chunk))
        s=type(cache)(*(v.cuda() for v in s))
        err=(prediction(net,s)-s.truth).square()
        masks=metric_masks(age[i:i+chunk].cuda(),durations[i:i+chunk].cuda(),s.valid)
        row=[]
        for mask in masks:
            row.extend(((err*mask).sum((1,2)),mask.sum((1,2))))
        collected.append(torch.stack(row,dim=-1).cpu().numpy())
    return np.concatenate(collected)


def heldout(args,root,prior):
    seal=json.loads((root/'seal.json').read_text(encoding='utf-8'))
    if seal['base_seal']!=file_hash(prior/'seal.json'):
        raise ValueError('Prior seal differs')
    for name,entry in seal['weights'].items():
        file=(prior if entry.get('external') else root)/name
        if file_hash(file)!=entry['sha']:
            raise ValueError(f'Checkpoint differs from seal {file}')
    samples,meta=tests(args.dataset,args.india,args.beijing)
    full=concat([s for s,_ in samples.values()])
    age=torch.cat([a for _,a in samples.values()],0)
    sizes=[len(s.gap) for s,_ in samples.values()]
    d=torch.from_numpy(np.repeat([duration(n) for n in samples],sizes).astype(np.int32))
    cut=np.cumsum(sizes)[:-1]
    clean=soften(full,FeedbackQuarantine(4,seal['feedback']).cuda())
    checks={}
    for host in seal['hosts']:
        for seed in seal['seeds']:
            start=time.perf_counter()
            h=host_factory(host).cuda()
            h.load_state_dict(torch.load(prior/f'host_{host}_{seed}.pt',map_location='cpu'))
            c=guarded_cache(h,full,clean,'cpu')
            for method in seal['methods']:
                net=factory(method).cuda().eval()
                stem=f'{host}_{method}_{seed}'
                net.load_state_dict(torch.load(root/f'{stem}.pt',map_location='cpu'))
                res=dict(zip(samples,np.split(score(net,c,age,d),cut)))
                path=root/f'{stem}.npz'
                np.savez_compressed(path,**res)
                checks[path.name]=file_hash(path)
            print(args.dataset,host,seed,'tested',round(time.perf_counter()-start,1),flush=True)
    json_write(root/'test_ledger.json',dict(fields=FIELDS,data=meta,seal=file_hash(root/'seal.json'),results=checks))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=('synthetic','transfer'),required=True)
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--beijing',type=Path)
    p.add_argument('--india',type=Path)
    p.add_argument('--hosts',choices=HOSTS,nargs='+',default=HOSTS)
    p.add_argument('--seeds',nargs='+',type=int,default=(11,22,33))
    p.add_argument('--methods',choices=(*METHODS,'bocpd_joint'),nargs='+',default=METHODS)
    p.add_argument('--steps',type=int,default=40)
    p.add_argument('--phase',choices=('fit','test','both'),default='both')
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    root,prior=args.out/args.dataset,args.runs/args.dataset
    root.mkdir(parents=True,exist_ok=True)
    if args.phase in ('fit','both'):
        if (root/'seal.json').exists():
            raise FileExistsError(root/'seal.json')
        source_fit(args,root,prior)
    if args.phase in ('test','both'):
        heldout(args,root,prior)


if __name__=='__main__':
    main()
