"""Paired seed and event-block confidence intervals for frozen replay runs."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from summarize_reversible_liquid import bootstrap_weights, interval, numeric, resample, rmse, sha


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def cohorts(domain, cases, meta):
    if domain=='synthetic':
        return {k:[[k]] for k in cases}
    if domain!='skab':
        return {'real_events':[[k] for k in meta['events']], **{k:[[k]] for k in meta['events']}}
    events=meta['events']
    categories={'all':list(events), 'synchronous':[k for k,v in events.items() if v['multichannel_departure_run']>=3]}
    for group in ('valve1','valve2','other'):
        categories[group]=[k for k,v in events.items() if v['group']==group]
    output={}
    for group,keys in categories.items():
        days=defaultdict(list)
        for k in keys:
            days[events[k]['onset'][:10]].append(k)
        output[group]=list(days.values())
    return output


def aggregate(domain,methodledgers,meta,seeds,metrics,winner='qualified'):
    sample=next(iter(methodledgers.values()))[seeds[0]]
    for i,(name,parts) in enumerate(cohorts(domain,sample,meta).items()):
        subrows={}
        for method,by_seed in methodledgers.items():
            if domain=='synthetic':
                subrows[method]=np.stack([by_seed[s][name].astype(float) for s in seeds])
            else:
                subrows[method]=np.stack([[sum(by_seed[s][k][0].astype(float) for k in p) for p in parts] for s in seeds])
        count=sum(len(sample[k]) for p in parts for k in p)
        unique=next(iter(subrows.values())).shape[1]
        draws=bootstrap_weights((len(seeds),unique),911207+i,repeats=4000) if unique>=2 else None
        for metric_index,metric in enumerate(metrics):
            x=2*metric_index
            totals={m:r.sum((0,1)) for m,r in subrows.items()}
            observed=next(iter(totals.values()))[x+1]
            assert all(v[x+1]==observed for v in totals.values())
            if not observed:
                continue
            estimates={m:float(np.sqrt(t[x]/t[x+1])) for m,t in totals.items()}
            boot={m:rmse(resample(r[:,:,x:x+2],draws))[:,0] for m,r in subrows.items()} if draws else {}
            for m,value in estimates.items():
                summary=totals[m]
                row=dict(case=name,metric=metric,method=m,rmse=value,rmse_ci=interval(boot[m]) if draws else None,
                         n=count,clusters=unique,points=int(observed/len(seeds)),
                         triggers_per_run=float(summary[-3]/(count*len(seeds))),
                         pre_triggers_per_run=float(summary[-2]/(count*len(seeds))),
                         recovery_trigger_rate=float(summary[-1]/(count*len(seeds))))
                with np.errstate(divide='ignore',invalid='ignore'):
                    row['relative_qualified_diff']=100.*(estimates[winner]/value-1.) if value else None
                    row['paired_ci']=interval(100.*(boot[winner]/boot[m]-1.)) if draws else None
                yield row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    seal=args.runs/'seal.json'; run=read(seal)
    rows=[]; meta_by_domain={}
    for site,setup in run['groups'].items():
        folder=args.runs/site
        ledger=read(folder/'test_ledger.json')
        assert sha(seal)==ledger['seal']
        seeds=setup['model']['seeds']
        assert len(ledger['outputs'])==len(setup['hosts'])*len(seeds)*len(run['methods'])
        by_host=defaultdict(lambda: defaultdict(dict))
        for filename,checksum in ledger['outputs'].items():
            path=folder/filename
            assert sha(path)==checksum
            host,rest=path.stem.split('_',1); method,seed=rest.rsplit('_',1)
            with np.load(path) as f:
                record={k:f[k] for k in f.files}
            assert all(np.all(np.isfinite(a)) and np.all(a>=0) for a in record.values())
            by_host[host][method][int(seed)]=record
        for host,results in by_host.items():
            rows.extend(dict(site=site,host=host,**v) for v in aggregate(site,results,ledger['source'],seeds,run['metrics']))
        meta_by_domain[site]=dict(source=ledger['source'],outputs=len(ledger['outputs']),seal=ledger['seal'])
    (args.out/'statistics.json').write_text(json.dumps(dict(rows=rows,meta=meta_by_domain),allow_nan=False),encoding='utf-8')
    with (args.out/'statistics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


if __name__=='__main__':
    main()
