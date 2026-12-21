"""Compare fixed operational choices without selecting thresholds on test labels."""
import argparse
from pathlib import Path
import json
from collections import defaultdict
import numpy as np
from external_flow_validation import save

def summary(rows):
    by=defaultdict(list)
    for r in rows:by[r['dataset'],r['method'],r['policy']].append(r)
    heads=[]
    for (data,method,policy),vals in by.items():
        head=dict(dataset=data,method=method,policy=policy,seeds=len(vals),within=sum(r['far']<=.01 for r in vals))
        for field in ['far','recall','empirical_roc_at_fpr1','average_precision','benign','attacks']:
            a=[r[field] for r in vals]
            head[field]=float(np.mean(a))
            head[field+'_sd']=float(np.std(a,ddof=1)) if len(a)>1 else None
        head['recall_at_budget']=head['recall'] if head['within']==len(vals) else None
        heads.append(head)
    return heads

def comparison(out,external,rows):
    trained=[r for r in rows if 'seed' in r]
    pairs=[]
    for x in ['portmap','insdn','udplag']:
        d=dict(np.load(external/(x+'.npz')))
        for name in ('flow_tail','flow_tail_static','flow_tail_gru','flow_bce_context','flow_tail_uncapped'):
            for policy in ('source_only','target_past'):
                a=[r for r in trained if r['dataset']==x and r['method']=='flow_tail_context' and r['policy']==policy]
                b=[r for r in trained if r['dataset']==x and r['method']==name and r['policy']==policy]
                assert len(a)==len(b)==5
                dif=[]
                for r,s in zip(a,b):
                    assert r['seed']==s['seed']
                    with np.load(out/f"{x}_flow_tail_context_{r['seed']}.npz") as f:
                        i=f['row']; p=f[policy]
                    with np.load(out/f"{x}_{name}_{r['seed']}.npz") as f:
                        assert np.array_equal(i,f['row'])
                        diff=p.astype(float)-f[policy]
                    dif.append(diff)
                mean=np.mean(dif,axis=0)
                y=d['ddos'][i]
                _,group=np.unique(np.column_stack((d['capture'][i],d['bin'][i]//30)),axis=0,return_inverse=True)
                n=group.max()+1
                W=np.random.default_rng(2004).multinomial(n,np.full(n,1/n),size=1000)
                def measure(mask):
                    count=np.bincount(group,weights=mask,minlength=n)
                    changed=np.bincount(group,weights=mean*mask,minlength=n)
                    den=W@count
                    ci=np.quantile((W[den>0]@changed)/den[den>0],[.025,.975])
                    return [float(mean[mask].mean()),float(ci[0]),float(ci[1])]
                pairs.append(dict(dataset=x,policy=policy,against=name,far_diff=measure(~y),recall_diff=measure(y),
                                  both_under_budget=all(r['far']<=.01 for r in a+b),
                                  positive_blocks=int(np.unique(group[y]).size),benign_blocks=int(np.unique(group[~y]).size)))
    return pairs

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--external',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    rows=json.loads((args.out/'budget_results.json').read_text())+json.loads((args.out/'classical.json').read_text())
    save(args.out/'summary.json',summary(rows))
    save(args.out/'paired.json',comparison(args.out,args.external,rows))
if __name__=='__main__':main()

