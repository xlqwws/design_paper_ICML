"""Frozen evaluation of causal rollback and counterfactual boundary ablations."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from accumulating_liquid_data import paired,synthetic
from dlvae_icml.joint_rollback import RollbackPlan,observe_reversals
from dlvae_icml.reversible_liquid import FeedbackQuarantine
from rollback_forecast import forecast,gated_host,oracle_plan
from run_accumulating_liquid import FIELDS,duration,factory,metric_masks
from run_reversible_liquid import file_hash,host_factory,json_write


SEED=4927619
METHODS=('joint','host','state','accumulating','joint_gru','bocpd_joint','imm')
ORACLES=('oracle_joint','oracle_host','oracle_state')
INFO=('revised_episodes','revised_entries')


def synthetic_cases():
    base=synthetic(768,SEED,'stationary')
    suite=paired(base,SEED+1)
    record={}
    for key,(x,age) in suite.items():
        d=torch.full((len(x.gap),),duration(key),dtype=torch.int32)
        record[key]=(x,age,d)
    return record


def estimate_scale(batch):
    clean=batch.target
    mask=batch.valid[:,1:]&batch.valid[:,:-1]
    diff=(clean[:,1:]-clean[:,:-1]).abs()
    terms=[]
    for i in range(clean.size(-1)):
        z=diff[:,:,i][mask[:,:,i]]
        terms.append(1.48*z.median() if len(z) else clean.new_tensor(.25))
    return torch.stack(terms).clamp(.11,.40)


def code_hash():
    return file_hash(Path(__file__).parent.parent/'src/dlvae_icml/joint_rollback.py')


def freeze(args,root):
    if args.dataset=='synthetic':
        old=args.previous/'synthetic'; main=args.runs/'synthetic'; joint=args.classical/'synthetic'
        from run_accumulating_liquid import HOSTS
        hosts=list(HOSTS); seeds=[11,22,33]
        source=synthetic(512,439881,'stationary')
        steps=estimate_scale(source).tolist()
    else:
        from prepare_real_rollback import make_source
        old,main,joint=(args.fit_dir,)*3
        training,_,meta=make_source(args.real,args.fit_dir)
        prior=json.loads((args.fit_dir/'weights.json').read_text(encoding='utf-8'))
        hosts=prior['hosts']; seeds=prior['seeds']; steps=estimate_scale(training).tolist()
    weights={}
    for host in hosts:
        for seed in seeds:
            for method in ('host','accumulating','joint_gru','bocpd_joint','imm'):
                if method=='host':
                    file=old/f'host_{host}_{seed}.pt'
                else:
                    file=(joint if method=='bocpd_joint' else main)/f'{host}_{method}_{seed}.pt'
                checksum=file_hash(file)
                if args.dataset!='synthetic' and prior['weights'][file.name]['sha']!=checksum:
                    raise ValueError(f'Source fit checksum mismatch {file}')
                weights[file.name]={'path':str(file.resolve()),'sha':checksum}
    payload=dict(hosts=hosts,seeds=seeds,weights=weights,scale=steps,seed=SEED,
                 feedback=.70,min_jump=.65,max_history=24 if args.dataset=='synthetic' else 768,code=code_hash(),
                 device=torch.cuda.get_device_name(),torch=torch.__version__)
    if args.dataset!='synthetic':
        payload['sources']=meta
    json_write(root/'seal.json',payload)


def summary(err,mask,revision):
    columns=[]
    for m in mask:
        columns.extend(((err*m).sum((1,2)),m.sum((1,2))))
    columns.extend(((revision>0).any(1),revision.sum(1)))
    return torch.stack(columns,dim=-1).cpu().numpy()


def real_masks(sample,age,d):
    valid=sample.valid & (torch.arange(sample.gap.size(1),device=age.device)[None,:,None]>=2)
    event=sample.shift if sample.shift.ndim==3 else sample.shift.unsqueeze(-1)
    res=metric_masks(age,d,valid)
    res[3]=valid&event
    return res


@torch.no_grad()
def evaluate(args,root):
    # Dynamic replay cohorts have changing batch sizes on the local Torch 1.13
    # build. The unfused JIT kernels avoid repeated CUDA code generation.
    torch._C._jit_set_nvfuser_enabled(False)
    sealed=json.loads((root/'seal.json').read_text(encoding='utf-8'))
    assert code_hash()==sealed['code']
    weights={}
    for name,data in sealed['weights'].items():
        original=Path(data['path']); relocated=root/'weights'/name
        file=original if original.is_file() else relocated
        if file_hash(file)!=data['sha']:
            raise ValueError(f'Frozen file differs from seal {file}')
        weights[name]={'path':file}
    if args.dataset=='synthetic':
        record=synthetic_cases(); source=dict(seed=SEED,case_type='matched_pairs')
        methods=(*METHODS,*ORACLES)
    else:
        from prepare_real_rollback import make_target
        record,source=make_target(args.real,args.fit_dir,getattr(args,'site',None))
        methods=METHODS
    from run_dual_evidence_liquid import concat
    groups={}
    for label,item in record.items():
        groups.setdefault(item[0].gap.size(1),{})[label]=item
    fixtures=[]
    for group in groups.values():
        values=concat([k[0] for k in group.values()])
        ages=torch.cat([k[1] for k in group.values()],0)
        durations=torch.cat([k[2] for k in group.values()],0)
        lengths=[len(k[0].gap) for k in group.values()]
        fixtures.append((values,ages,durations,list(group),np.cumsum(lengths)[:-1]))
    det=torch.tensor(sealed['scale'],device='cuda')
    gate=FeedbackQuarantine(4,sealed['feedback']).cuda().eval()
    chunk=224
    audit={}
    for host_name in sealed['hosts']:
        for seed in sealed['seeds']:
            started=time.perf_counter()
            host=host_factory(host_name).cuda().eval()
            host.load_state_dict(torch.load(weights[f'host_{host_name}_{seed}.pt']['path'],map_location='cpu'))
            nets={}
            for key in ('accumulating','joint_gru','bocpd_joint','imm'):
                model=factory(key).cuda().eval()
                model.load_state_dict(torch.load(weights[f'{host_name}_{key}_{seed}.pt']['path'],map_location='cpu'))
                nets[key]=model
            by_method={key:{} for key in methods}
            for values,ages,durations,labels,cuts in fixtures:
                rows={key:[] for key in methods}
                for i in range(0,len(values.gap),chunk):
                    sl=slice(i,i+chunk); s=values.take(sl).to('cuda')
                    age=ages[sl].cuda(); d=durations[sl].cuda()
                    decisions=observe_reversals(s.obs,s.visible,s.gap,det,sealed['min_jump'],sealed['max_history'])
                    if args.dataset=='synthetic':
                        oracle=oracle_plan(s,age,d)
                        valid=s.valid & (torch.arange(32,device='cuda')[None,:,None]>=2)
                        masks=metric_masks(age,d,valid)
                    else:
                        masks=real_masks(s,age,d)
                    base=gated_host(host,gate,s)
                    correction_ref=s.obs-base
                    revisions=torch.zeros_like(s.gap,dtype=torch.int32)
                    for key in methods:
                        if key in nets:
                            prediction=base+nets[key](correction_ref,s.visible,s.gap)
                            revision=revisions
                        elif key.startswith('oracle_'):
                            prediction,revision=forecast(host,nets['accumulating'].core,gate,s,oracle,key[7:],base)
                        else:
                            prediction,revision=forecast(host,nets['accumulating'].core,gate,s,decisions,key,base)
                        rows[key].append(summary((prediction-s.target).square(),masks,revision))
                for key,parts in rows.items():
                    by_method[key].update(zip(labels,np.split(np.concatenate(parts),cuts)))
            for key,score in by_method.items():
                out=root/f'{host_name}_{key}_{seed}.npz'
                np.savez_compressed(out,**score)
                audit[out.name]=file_hash(out)
            print(args.dataset,host_name,seed,'elapsed',round(time.perf_counter()-started,1),flush=True)
    json_write(root/'test_ledger.json',dict(fields=FIELDS+INFO,source=source,methods=methods,
                                          seal=file_hash(root/'seal.json'),outputs=audit))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=('synthetic','real'),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--previous',type=Path); p.add_argument('--runs',type=Path); p.add_argument('--classical',type=Path)
    p.add_argument('--real',type=Path); p.add_argument('--fit-dir',type=Path)
    p.add_argument('--phase',choices=('fit','test','both'),default='both')
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    root=a.out/a.dataset; root.mkdir(parents=True,exist_ok=True)
    if a.phase in ('fit','both'):
        if (root/'seal.json').exists():
            raise FileExistsError(root/'seal.json')
        freeze(a,root)
    if a.phase in ('test','both'):
        evaluate(a,root)


if __name__=='__main__':
    main()
