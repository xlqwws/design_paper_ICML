"""Paired effects of host-input protection on newly generated and new-period tests."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from summarize_reversible_liquid import bootstrap_weights, interval, numeric, read, resample, rmse, set_cases, sha


def analysis(root, dataset):
    source, test = read(root/'seal.json'),read(root/'test_ledger.json')
    assert sha(root/'seal.json') == test['seal']
    assert len(test['results']) == len(source['hosts'])*len(source['methods'])*len(source['seeds'])
    assert all(sha(root/n)==w['sha'] for n,w in source['weights'].items())
    archive, counts = defaultdict(dict),{}
    for name,checksum in test['results'].items():
        f = root/name
        assert sha(f)==checksum
        host,tail = f.stem.split('_',1)
        method,seed = tail.rsplit('_',1)
        with np.load(f) as a:
            tensors={k:a[k] for k in a.files}
        for case,value in tensors.items():
            assert value.shape[1]==2*len(test['fields']) and np.isfinite(value).all()
            recorded=value[:,1::2]
            if case in counts:
                np.testing.assert_array_equal(recorded,counts[case])
            else:
                counts[case]=recorded
        archive[host,method][int(seed)]=tensors
    rows, contrasts = [],[]
    cases = [(name,keys) for name,keys in set_cases(counts.keys()) if keys]
    for k,(case,parts) in enumerate(cases):
        width = 1 if dataset=='synthetic' else 7
        begin = np.arange(0,len(counts[parts[0]]),width)
        samples = bootstrap_weights((len(source['seeds']),len(begin)),529771+k)
        for host in source['hosts']:
            est,bootstrap={},{}
            for method in source['methods']:
                d = archive[host,method]
                values = np.stack([sum(d[s][c].astype(float) for c in parts) for s in source['seeds']])
                est[method] = rmse(values.sum(axis=(0,1)))
                bootstrap[method] = rmse(resample(np.add.reduceat(values,begin,axis=1),samples))
                for j,field in enumerate(test['fields']):
                    val = numeric(est[method][j])
                    rows.append(dict(dataset=dataset,host=host,case=case,method=method,metric=field,
                                     rmse=val,ci=interval(bootstrap[method][:,j]) if val is not None else None,
                                     episodes=sum(len(counts[c]) for c in parts)))
            if len(parts)==1 and dataset=='transfer':
                continue
            method='guard_reversible'
            for ref in source['methods']:
                if ref==method:
                    continue
                for j,field in enumerate(test['fields']):
                    with np.errstate(divide='ignore',invalid='ignore'):
                        change=100.*(est[method][j]/est[ref][j]-1.)
                        draws=100.*(bootstrap[method][:,j]/bootstrap[ref][:,j]-1.)
                    if np.isfinite(change):
                        contrasts.append(dict(dataset=dataset,host=host,case=case,reference=ref,metric=field,
                                              delta=float(change),ci=interval(draws)))
    return rows,contrasts,test['data']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    report={'rows':[],'paired':[],'test':{}}
    for dataset in ('synthetic','transfer'):
        rows,paired,meta=analysis(a.runs/dataset,dataset)
        report['rows'].extend(rows)
        report['paired'].extend(paired)
        report['test'][dataset]=meta
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'quarantine.json').write_text(json.dumps(report,allow_nan=False,separators=(',',':')),encoding='utf-8')
    with (a.out/'quarantine.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=('dataset','host','case','method','metric','rmse','ci_025','ci_975','episodes'))
        w.writeheader()
        for row in report['rows']:
            flat=row.copy()
            flat['ci_025'],flat['ci_975']=flat.pop('ci') or (None,None)
            w.writerow(flat)


if __name__=='__main__':
    main()
