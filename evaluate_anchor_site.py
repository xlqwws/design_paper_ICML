"""Bind source and commissioning cutoffs to an independently captured testbed."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from external_flow_validation import save,sha
from run_distribution import load,nullable,prepare_fit
from run_multiscale import prepared
from run_anchor_residual import ROOT,Scorer,means,make_pack,metrics


def main():
    p=argparse.ArgumentParser()
    for k in ('manifest','run','out','target'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--calibration',type=Path,nargs='*',default=[])
    p.add_argument('--site',default='iiot_industrial')
    p.add_argument('--reuse-seal',type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((ROOT/'configs/anchor_residual.json').read_text())
    spec=json.loads(a.manifest.read_text())
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    args=argparse.Namespace(out=a.run)
    model=Scorer(args,spec,cfg)
    sealed=json.loads((a.run/'sealed.json').read_text())
    assert sha(a.run/'fit.json')==sealed['model']
    assert sha(a.run/'calibration_ledgers.npz')==sealed['scores']
    assert all(sha(Path(k))==v for k,v in sealed['calibration_hashes'].items())
    policies={'source':sealed['limits']['source']}
    cal_scored={}
    capture_audit=json.loads(a.target.with_suffix('.json').read_text())
    for item in a.calibration:
        audit=json.loads(item.with_suffix('.json').read_text())
        assert not ({x['name'] for x in audit['groups']}&{x['name'] for x in capture_audit['groups']})
        p=make_pack(item,'normal','all',15000,cfg)
        scores=means(model(p))
        for m,g in sealed['gates'].items():
            scores['sealed_'+m]=scores[m] if g['enabled'] else scores['knn']
        cal_scored[item.stem]=scores
    if cal_scored:
        cuts,_=prepare_fit(None,list(cal_scored.values()),cfg['alpha'])
        policies['target_normal']={p:{k:nullable(v) for k,v in c.items()} for p,c in cuts.items()}
        np.savez_compressed(a.out/'target_calibration_scores.npz',
            **{f'{group}__{k}':v for group,b in cal_scored.items() for k,v in b.items()})
    if a.reuse_seal:
        original=json.loads(a.reuse_seal.read_text())
        assert original['policies']==policies and original['source']==sha(a.run/'sealed.json')
    save(a.out/'frozen_site.json',dict(source=sha(a.run/'sealed.json'),model=sha(a.run/'fit.json'),
         policies=policies,method='separate ICMP-capture benign flows; relative clock supplies no calendar ordering',
         calibration={str(f):sha(f) for f in a.calibration},target=sha(a.target),target_audit=sha(a.target.with_suffix('.json'))))
    d=load(a.target)
    ix=np.flatnonzero(d['attack']|d['benign'])
    chunks=[model(prepared(d,ix[j:j+40000],1,cfg)) for j in range(0,len(ix),40000)]
    scores={m:np.concatenate([x[m] for x in chunks],axis=1) for m in chunks[0]}
    for m,g in sealed['gates'].items():
        scores['sealed_'+m]=scores[m] if g['enabled'] else scores['knn']
    np.savez_compressed(a.out/'site_scores.npz',rows=ix,**scores)
    y=d['attack'][ix]
    cap=d['capture'][ix]
    w=d['weight'][ix]
    blocks=np.column_stack((cap,d['time'][ix]//60000000))
    mix=d['mixed'][ix]
    rows=[]
    for scope,s in policies.items():
        for policy,cuts in s.items():
            for g in [-1,*np.unique(cap)]:
                chosen=mix if g==-1 else (mix&(cap==g))
                if not chosen.any() or len(np.unique(y[chosen]))<2:
                    continue
                for method,threshold in cuts.items():
                    alarm=scores[method].mean(0)[chosen]>(threshold if threshold is not None else np.inf)
                    rows.append(dict(site=a.site,capture=int(g),method=method,scope=scope,policy=policy,
                                     cutoff=threshold,**metrics(y[chosen],alarm,w[chosen],blocks[chosen])))
    save(a.out/'results.json',rows)
    print('Industrial tested',len(ix),'mixed',int(mix.sum()),'methods x captures',len(rows),flush=True)


if __name__=='__main__':
    main()
