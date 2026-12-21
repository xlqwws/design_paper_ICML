"""Follow-up on fresh tests: keep unverified feedback out of the frozen host."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from dlvae_icml.reversible_liquid import FeedbackQuarantine
from reversible_liquid_data import Beijing, CHANNELS, concat, file_hash, load_seoul, paired_synthetic, replay, source_data
from run_reversible_liquid import (FIELDS, adapter_factory, adapter_fit, host_cache,
                                  host_factory, json_write, save_weights, score)


GUARD = ('reversible','joint_gru','instant')
RAW = (*GUARD,'dual')
FRESH_SEED = 1524471


@torch.no_grad()
def soften(sequence, guard):
    pieces = []
    for i in range(0,len(sequence.gap),512):
        s = sequence.take(slice(i,i+512)).to('cuda')
        pieces.append(guard(s.obs,s.gap,s.visible)[0].to(sequence.obs.device))
    return sequence._replace(obs=torch.cat(pieces,dim=0))


def guarded_cache(net, raw, cleaned, device='cuda'):
    c = host_cache(net,cleaned,device=device)
    delta = raw.obs.to(device) - cleaned.obs.to(device)
    return c._replace(residual=c.residual + torch.where(c.visible,delta,0.))


def unseen(dataset, args):
    if dataset == 'synthetic':
        return paired_synthetic(1024,FRESH_SEED,('jump','pulse','burst','sparse_jump','sparse_pulse')), dict(seed=FRESH_SEED)
    city = Beijing(args.beijing)
    sites = load_seoul(args.seoul,city.center,city.scale,'2019-07-01','2019-10-01')
    test = {}
    for i,(site,s) in enumerate(sites.items()):
        for kind in ('natural','jump','pulse','burst'):
            test[f'S{site}_{kind}'] = s if kind=='natural' else replay(s,FRESH_SEED+i,kind)
    return test, dict(period='2019-Q3',sites=list(sites),sha=file_hash(args.seoul),seed=FRESH_SEED)


def train(args, root, prior):
    source = json.loads((prior/'seal.json').read_text(encoding='utf-8'))
    t,v,meta = source_data(args.dataset,args.beijing)
    guard = FeedbackQuarantine(CHANNELS,.70).cuda()
    t_clean,v_clean = soften(t,guard),soften(v,guard)
    weights = {}
    for host in source['hosts']:
        for seed in source['seeds']:
            w = prior/f'host_{host}_{seed}.pt'
            if file_hash(w) != source['weights'][w.name]['sha']:
                raise ValueError(f'Unverified host weights {w}')
            net = host_factory(host).cuda()
            net.load_state_dict(torch.load(w,map_location='cpu'))
            a,b = guarded_cache(net,t,t_clean),guarded_cache(net,v,v_clean)
            start = time.perf_counter()
            for method in GUARD:
                adapt, trace = adapter_fit(method, seed, a, b, args.steps)
                w = root/f'{host}_guard_{method}_{seed}.pt'
                weights[w.name] = dict(sha=save_weights(adapt,w),trace=trace)
            print(args.dataset,'guard fit',host,seed,round(time.perf_counter()-start,1),flush=True)
    json_write(root/'seal.json',dict(weights=weights,hosts=source['hosts'],seeds=source['seeds'],
                                     methods=(*RAW,*['guard_'+m for m in GUARD]),source=meta,
                                     baseline_seal=file_hash(prior/'seal.json'),steps=args.steps,strength=.70))


def evaluate(args, root, prior):
    seal = json.loads((root/'seal.json').read_text(encoding='utf-8'))
    original = json.loads((prior/'seal.json').read_text(encoding='utf-8'))
    if file_hash(prior/'seal.json') != seal['baseline_seal']:
        raise ValueError('Original frozen reference was changed')
    test,meta = unseen(args.dataset,args)
    nt = np.cumsum([len(x.gap) for x in test.values()])[:-1]
    full = concat(list(test.values()))
    guarded = soften(full,FeedbackQuarantine(CHANNELS,seal['strength']).cuda())
    rows = {}
    for host in seal['hosts']:
        for seed in seal['seeds']:
            net = host_factory(host).cuda()
            net.load_state_dict(torch.load(prior/f'host_{host}_{seed}.pt',map_location='cpu'))
            a,b = host_cache(net,full,'cpu'),guarded_cache(net,full,guarded,'cpu')
            for method in seal['methods']:
                name = f'{host}_{method}_{seed}'
                safe = method.startswith('guard_')
                w = (root if safe else prior)/f'{name}.pt'
                record = (seal if safe else original)['weights'][w.name]
                if file_hash(w) != record['sha']:
                    raise ValueError(f'Weights do not match seal {w}')
                control = adapter_factory(method[len('guard_'):] if safe else method).cuda().eval()
                control.load_state_dict(torch.load(w,map_location='cpu'))
                arrays = dict(zip(test,np.split(score(control,b if safe else a,512),nt)))
                path = root/f'{name}.npz'
                np.savez_compressed(path,**arrays)
                rows[path.name] = file_hash(path)
            print(args.dataset,'guard test',host,seed,flush=True)
    json_write(root/'test_ledger.json',dict(fields=FIELDS,data=meta,seal=file_hash(root/'seal.json'),results=rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True,choices=('synthetic','transfer'))
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--beijing',type=Path)
    p.add_argument('--seoul',type=Path)
    p.add_argument('--steps',type=int,default=40)
    p.add_argument('--phase',choices=('fit','test','both'),default='both')
    a = p.parse_args()
    prior,root = a.runs/a.dataset,a.out/a.dataset
    root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if a.phase in ('fit','both'):
        train(a,root,prior)
    if a.phase in ('test','both'):
        evaluate(a,root,prior)


if __name__ == '__main__':
    main()
