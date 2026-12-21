"""Test a supplementary 1% nominal threshold across two UDP capture families."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from external_flow_validation import assess,save,sha
from evaluate_tail_holdout import assess_external
from run_distribution import load,nullable,prepare_fit
from run_multiscale import prepared
from run_tail_rank import ROOT,Scorer,verify


def main():
    p=argparse.ArgumentParser()
    for k in ('data','source','base','external','outer','out'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((ROOT/'configs/tail_rank.json').read_text())
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    context=argparse.Namespace(out=a.base,data=a.data,source=a.source)
    verify(context,cfg)
    risk=float(cfg['budget'])
    model=Scorer(context,cfg)
    batches={}
    for tag in ('netbios_cal','mssql_cal'):
        d=load(a.source/(tag+'.npz'))
        ix=np.flatnonzero(d['benign'])
        assert len(ix)>=99
        batches[tag]={k:v.mean(0) for k,v in model(prepared(d,ix,1,cfg)).items()}
    cuts,_=prepare_fit(None,list(batches.values()),risk)
    np.savez_compressed(a.out/'calibration_scores.npz',
                        **{f'{tag}__{k}':v for tag,rows in batches.items() for k,v in rows.items()})
    save(a.out/'freeze.json',dict(nominal_alpha=risk,batches={k:len(v['tail_liquid']) for k,v in batches.items()},
        source={k:sha(a.source/(k+'.npz')) for k in batches},
        model=sha(a.base/'weights.json'),code=sha(Path(__file__)),
        limits={p:{k:nullable(v) for k,v in c.items()} for p,c in cuts.items()}))
    rows=[]
    for site,path in [('udp_lag',a.data/'udp_lag.npz'),('iomt_prism',a.external)]:
        d=load(path)
        recorded=load(a.outer/f'{site}_scores.npz')
        ix=recorded['row']
        good=d['mixed'][ix] if site=='iomt_prism' else np.ones(len(ix),bool)
        label=d['attack'][ix][good]
        w=d.get('weight',np.ones(len(d['time'])))[ix][good]
        blocks=np.column_stack((d['capture'][ix][good],d['time'][ix][good]//300000000))
        for scheme,cut in cuts.items():
            for method,t in cut.items():
                score=recorded[method].mean(0)[good]
                rows.append(dict(site=site,policy=scheme,method=method,threshold=nullable(t),
                            **assess_external(score,label,w,blocks,t)))
    save(a.out/'results.json',rows)
    print(len(rows),'two-family threshold sensitivity estimates',flush=True)


if __name__=='__main__':
    main()
