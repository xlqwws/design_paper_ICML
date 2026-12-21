"""Event-clustered confidence intervals and paired host/state interventions."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from summarize_reversible_liquid import bootstrap_weights,interval,numeric,read,resample,rmse,sha


def read_run(root):
    model,ledger=read(root/'seal.json'),read(root/'test_ledger.json')
    assert ledger['seal']==sha(root/'seal.json')
    assert len(ledger['outputs'])==len(model['hosts'])*len(model['seeds'])*len(ledger['methods'])
    for name,weight in model['weights'].items():
        bundled=root/'weights'/name
        source=bundled if bundled.is_file() else Path(weight['path'])
        assert sha(source)==weight['sha']
    rows=defaultdict(dict); sizes={}; masks={}
    for name,h in ledger['outputs'].items():
        p=root/name
        assert sha(p)==h
        host,tail=p.stem.split('_',1); method,seed=tail.rsplit('_',1)
        with np.load(p) as x:
            record={k:x[k] for k in x.files}
        for case,r in record.items():
            assert r.shape[-1]==22 and np.isfinite(r).all() and (r>=0).all()
            count=r[:,1:20:2]
            if case in masks:
                np.testing.assert_array_equal(count,masks[case])
            masks[case]=count; sizes[case]=len(r)
        rows[host,method][int(seed)]=record
    return model,ledger,rows,sizes


def groups(ledger,sizes):
    if 'target' not in ledger['source']:
        return {(c,1):[c] for c in sizes}
    metadata=ledger['source']['events']
    options={('all_events',1):list(metadata),('synchronous_events',1):[k for k,v in metadata.items() if v['synchrony']>=3]}
    if 'background' in sizes:
        options['background',7]=['background']
    options.update({(k,1):[k] for k in metadata})
    return {k:v for k,v in options.items() if v}


def read_total(data,parts,model_seeds):
    # Within a site each labelled row-array contributes one whole event.
    # A synthetic case has one row per independent episode.
    return np.stack([np.concatenate([data[seed][key].astype(float) for key in parts],axis=0)
                     for seed in model_seeds])


def study(root,domain,seed_start):
    model,ledger,rows,sizes=read_run(root)
    records,pairs,causes=[],[],[]
    fields=ledger['fields'][:10]
    for n,((case,width),parts) in enumerate(groups(ledger,sizes).items()):
        count=sum(sizes[k] for k in parts)
        start=np.arange(0,count,width)
        draws=bootstrap_weights((len(model['seeds']),len(start)),seed_start+n)
        sufficient=len(start)>=2
        for h in model['hosts']:
            vals,bt={},{}
            for key in ledger['methods']:
                raw=read_total(rows[h,key],parts,model['seeds'])
                totals=raw.sum((0,1)); point=rmse(totals[:20]); vals[key]=point
                sampled=resample(np.add.reduceat(raw,start,axis=1),draws); estimate=rmse(sampled[:,:20]); bt[key]=estimate
                for j,field in enumerate(fields):
                    x=totals[j*2+1]
                    records.append(dict(domain=domain,host=h,case=case,method=key,endpoint=field,
                                        rmse=numeric(point[j]),ci=interval(estimate[:,j]) if x and sufficient else None,
                                        episodes=count,points=int(round(x/len(model['seeds']))),
                                        revised_rate=float(totals[20]/(count*len(model['seeds']))),
                                        revisions_mean=float(totals[21]/(count*len(model['seeds'])))))
            for method in ledger['methods']:
                if method=='joint':
                    continue
                with np.errstate(divide='ignore',invalid='ignore'):
                    change=100.*(vals['joint']/vals[method]-1.)
                    change_draw=100.*(bt['joint']/bt[method]-1.)
                for j,field in enumerate(fields):
                    if np.isfinite(change[j]):
                        pairs.append(dict(domain=domain,host=h,case=case,reference=method,endpoint=field,
                                          delta=float(change[j]),ci=interval(change_draw[:,j]) if sufficient else None))
            if domain=='synthetic' and case.startswith('fault'):
                j=fields.index('recovery5')
                b=vals['accumulating'][j]**2
                d0=bt['accumulating'][:,j]**2
                for prefix in ('','oracle_'):
                    a,s,joint=(vals[prefix+k][j]**2 for k in ('host','state','joint'))
                    ab,sb,jb=(bt[prefix+k][:,j]**2 for k in ('host','state','joint'))
                    host_eff=(b-a+s-joint)/2.; state_eff=(b-s+a-joint)/2.
                    hbt=(d0-ab+sb-jb)/2.; sbt=(d0-sb+ab-jb)/2.
                    causes.append(dict(host=h,case=case,branch=prefix or 'actual',base_mse=float(b),
                                       host_mse_recovered=float(host_eff),host_ci=interval(hbt),
                                       state_mse_recovered=float(state_eff),state_ci=interval(sbt)))
    return records,pairs,causes,dict(device=model['device'],outputs=len(ledger['outputs']),source=ledger['source'],
                                     seal=ledger['seal'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    output={'rows':[],'paired':[],'mechanism':[],'provenance':{}}
    domains=[(kind,a.runs/kind) for kind in ('synthetic','sandy','pioneer')]
    if (a.runs/'herbert').exists():
        domains.extend((x.name,x) for x in sorted((a.runs/'herbert').iterdir()) if x.is_dir())
    for i,(kind,path) in enumerate(domains):
        rows,pairs,cause,meta=study(path,kind,91301+i)
        output['rows'].extend(rows);output['paired'].extend(pairs);output['mechanism'].extend(cause)
        output['provenance'][kind]=meta
    (a.out/'statistics.json').write_text(json.dumps(output,allow_nan=False,separators=(',',':')),encoding='utf-8')
    with (a.out/'statistics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        headers=('domain','host','case','method','endpoint','rmse','ci_025','ci_975','episodes','points',
                 'revised_rate','revisions_mean')
        writer=csv.DictWriter(f,fieldnames=headers); writer.writeheader()
        for row in output['rows']:
            row=row.copy(); row['ci_025'],row['ci_975']=row.pop('ci') or (None,None)
            writer.writerow(row)


if __name__=='__main__':
    main()
