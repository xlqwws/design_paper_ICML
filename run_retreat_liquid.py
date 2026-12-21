"""Weight-matched rollback follow-up on a new seed and independent calendar quarter."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from accumulating_liquid_data import concat, external, file_hash, paired, synthetic
from dlvae_icml.retreat_liquid import RetreatLiquid
from dlvae_icml.reversible_liquid import FeedbackQuarantine
from run_accumulating_liquid import AccumulationAdapter, FIELDS, duration, factory, score
from run_quarantined_feedback import guarded_cache, soften
from run_reversible_liquid import host_factory, json_write


SEED=3607181
METHODS=('retreat','accumulating','reversible','joint_gru','bocpd_joint','imm')


def data(kind,india,beijing):
    if kind=='synthetic':
        return paired(synthetic(1024,SEED,'stationary'),SEED+1),{'seed':SEED}
    sites,meta=external(india,beijing,'2019-07-01','2019-10-01','2019-Q3')
    result={}
    for i,(site,base) in enumerate(sites.items()):
        result[site+'_natural']=(base,torch.full(base.gap.shape,-10,dtype=torch.int32))
        result.update({site+'_'+k:v for k,v in paired(base,SEED+i+2).items() if k!='stationary'})
    return result,meta


def run(a):
    reference=a.runs/a.dataset
    old=a.previous/a.dataset
    robust=a.joint/a.dataset
    dest=a.out/a.dataset
    dest.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((reference/'seal.json').read_text(encoding='utf-8'))
    if file_hash(old/'seal.json')!=manifest['base_seal']:
        raise ValueError('Base host seal mismatch')
    other=json.loads((robust/'seal.json').read_text(encoding='utf-8'))
    checks={}
    for host in manifest['hosts']:
        for seed in manifest['seeds']:
            base=old/f'host_{host}_{seed}.pt'
            checks[str(base)]=manifest['weights'][base.name]['sha']
            for kind in METHODS[1:]:
                available=robust if kind=='bocpd_joint' else reference
                f=available/f'{host}_{kind}_{seed}.pt'
                checks[str(f)]=(other if kind=='bocpd_joint' else manifest)['weights'][f.name]['sha']
    if not all(file_hash(p)==h for p,h in checks.items()):
        raise ValueError('Frozen weights differ')
    phase=dict(hosts=manifest['hosts'],methods=METHODS,seeds=manifest['seeds'],pause=2,
               source_seal=file_hash(reference/'seal.json'),robust_seal=file_hash(robust/'seal.json'),
               architecture=file_hash(Path(__file__).parent.parent/'src/dlvae_icml/retreat_liquid.py'))
    json_write(dest/'seal.json',phase)
    samples,meta=data(a.dataset,a.india,a.beijing)
    full=concat([s for s,_ in samples.values()])
    ages=torch.cat([t for _,t in samples.values()],0)
    sizes=[len(s.gap) for s,_ in samples.values()]
    durations=torch.from_numpy(np.repeat([duration(k) for k in samples],sizes).astype(np.int32))
    pos=np.cumsum(sizes)[:-1]
    clean=soften(full,FeedbackQuarantine(4,manifest['feedback']).cuda())
    ledgers={}
    for host in phase['hosts']:
        for seed in phase['seeds']:
            model=host_factory(host).cuda()
            model.load_state_dict(torch.load(old/f'host_{host}_{seed}.pt',map_location='cpu'))
            cache=guarded_cache(model,full,clean,'cpu')
            for m in METHODS:
                as_name='accumulating' if m=='retreat' else m
                net=factory(as_name).cuda().eval()
                if m=='retreat':
                    assert isinstance(net,AccumulationAdapter)
                    net.core=RetreatLiquid(4,2).cuda()
                models=robust if m=='bocpd_joint' else reference
                net.load_state_dict(torch.load(models/f'{host}_{as_name}_{seed}.pt',map_location='cpu'))
                rows=dict(zip(samples,np.split(score(net,cache,ages,durations),pos)))
                file=dest/f'{host}_{m}_{seed}.npz'
                np.savez_compressed(file,**rows)
                ledgers[file.name]=file_hash(file)
            print(a.dataset,'retreat verified',host,seed,flush=True)
    json_write(dest/'test_ledger.json',dict(fields=FIELDS,data=meta,seal=file_hash(dest/'seal.json'),results=ledgers))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True,choices=('synthetic','transfer'))
    for key in ('runs','previous','joint','out','india','beijing'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    run(a)


if __name__=='__main__':
    main()
