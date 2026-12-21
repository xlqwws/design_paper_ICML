"""Fit common hosts and controls on the other station, then seal the holdout."""
import argparse
import time

import numpy as np
import torch

from dlvae_icml.reversible_liquid import FeedbackQuarantine
from prepare_real_rollback import HERBERT_TARGET,SITES,make_source,setup
from run_accumulating_liquid import HOSTS,fit_adapter
from run_innovation_liquid import fit
from run_joint_rollback import evaluate,freeze
from run_quarantined_feedback import guarded_cache,soften
from run_reversible_liquid import RidgeHost,host_factory,json_write,ridge_features,save_weights,file_hash
from pathlib import Path


@torch.no_grad()
def fit_ridge(tr,seed):
    model=RidgeHost().cuda()
    rows=np.random.default_rng(seed).integers(len(tr.gap),size=len(tr.gap))
    samples=tr.take(rows); design=ridge_features(samples)
    for j in range(samples.target.size(-1)):
        # The benchmark supplies three physical channels. Keep the fourth
        # predictor at zero when its reserved input slot has no valid target.
        mask=samples.valid[:,:,j]
        if not mask.any():
            continue
        x=design[mask].double(); y=samples.target[:,:,j][mask].double()
        penalty=.001*len(x)*torch.eye(x.size(-1),device=x.device,dtype=x.dtype)
        model.coefficients[:,j]=torch.linalg.solve(x.T@x+penalty,x.T@y).float()
    return model


def learn(args):
    args.fit_dir.mkdir(parents=True,exist_ok=True)
    if (args.fit_dir/'weights.json').exists():
        raise FileExistsError(args.fit_dir/'weights.json')
    if not args.resume or not (args.fit_dir/'protocol.json').is_file():
        setup(args.real,args.fit_dir,args.target)
    tr,va,source=make_source(args.real,args.fit_dir)
    tr,va=tr.to('cuda'),va.to('cuda')
    quarantine=FeedbackQuarantine(4,.70).cuda()
    tr_g,va_g=soften(tr,quarantine),soften(va,quarantine)
    audit={}
    for h in args.hosts:
        for seed in args.seeds:
            stamp=time.perf_counter()
            filenames=[f'host_{h}_{seed}.pt',*[f'{h}_{k}_{seed}.pt' for k in ('accumulating','joint_gru','bocpd_joint','imm')]]
            if args.resume and all((args.fit_dir/n).is_file() for n in filenames):
                audit.update({n:dict(sha=file_hash(args.fit_dir/n),trace=[],resumed=True) for n in filenames})
                continue
            if h=='ridge':
                net=fit_ridge(tr,seed); trace=[]
            else:
                net,_,trace=fit(h,'static',seed,tr,va,args.host_steps,factory=lambda name,_:host_factory(name))
            p=args.fit_dir/f'host_{h}_{seed}.pt'
            audit[p.name]=dict(sha=save_weights(net,p),trace=trace)
            train,val=guarded_cache(net,tr,tr_g),guarded_cache(net,va,va_g)
            for key in ('accumulating','joint_gru','bocpd_joint','imm'):
                mod,record=fit_adapter(key,seed,train,val,args.steps)
                p=args.fit_dir/f'{h}_{key}_{seed}.pt'
                audit[p.name]=dict(sha=save_weights(mod,p),trace=record)
            print(args.target,'source only',h,seed,round(time.perf_counter()-stamp,1),flush=True)
    json_write(args.fit_dir/'weights.json',dict(hosts=args.hosts,seeds=args.seeds,source=source,weights=audit,
                                                host_steps=args.host_steps,steps=args.steps))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=(*SITES,'herbert'),required=True)
    p.add_argument('--real',type=Path,required=True)
    p.add_argument('--fit-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--hosts',nargs='+',choices=HOSTS,default=HOSTS)
    p.add_argument('--seeds',nargs='+',type=int,default=(11,22,33))
    p.add_argument('--steps',type=int,default=32)
    p.add_argument('--host-steps',type=int,default=96)
    p.add_argument('--phase',choices=('fit','test','both'),default='both')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args(); a.dataset='real'
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    a.out.mkdir(parents=True,exist_ok=True)
    if a.phase in ('fit','both'):
        learn(a)
    if a.target=='herbert':
        targets=[(site,a.out/site) for site in HERBERT_TARGET]
    else:
        targets=[(None,a.out)]
    for site,path in targets:
        a.site=site
        path.mkdir(parents=True,exist_ok=True)
        if a.phase in ('fit','both'):
            freeze(a,path)
        if a.phase in ('test','both'):
            evaluate(a,path)


if __name__=='__main__':
    main()
