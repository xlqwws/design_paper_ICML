"""Validate sealed rollouts and compute paired seed/time-block intervals."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def collect(root):
    frozen = read(root/'seal.json')
    scores = read(root/'test_ledger.json')
    assert sha(root/'seal.json') == scores['seal']
    assert len(scores['results']) == len(frozen['hosts'])*len(frozen['methods'])*len(frozen['seeds'])
    assert all(sha(root/n) == info['sha'] for n,info in frozen['weights'].items())
    data, count_by_case = defaultdict(dict), {}
    for name,digest in scores['results'].items():
        path = root/name
        assert sha(path) == digest
        host, tail = path.stem.split('_',1)
        method,seed = tail.rsplit('_',1)
        with np.load(path) as stored:
            run = {k:stored[k] for k in stored.files}
        for case, arr in run.items():
            assert arr.shape[1] == 2*len(scores['fields'])
            assert np.isfinite(arr).all() and (arr>=0).all()
            counts = arr[:,1::2]
            if case in count_by_case:
                np.testing.assert_array_equal(counts,count_by_case[case])
            else:
                count_by_case[case] = counts
        data[host,method][int(seed)] = run
    return frozen,scores,data


def rmse(arr):
    x,n = arr[...,0::2],arr[...,1::2]
    return np.sqrt(np.divide(x,n,out=np.full_like(x,np.nan),where=n>0))


def numeric(x):
    return float(x) if np.isfinite(x) else None


def interval(values):
    finite = values[np.isfinite(values)]
    if len(finite) < .95*len(values):
        return None
    return np.quantile(finite,[.025,.975]).tolist()


def set_cases(keys):
    groups = [(k,[k]) for k in keys]
    if any(k.startswith('S') for k in keys):
        for kind in ('natural','jump','pulse','burst'):
            groups.insert(0,('Seoul_'+kind,[k for k in keys if k.startswith('S') and k.endswith('_'+kind)]))
        groups.insert(4,('Beijing_natural',[k for k in keys if k.startswith('B')]))
    return groups


def bootstrap_weights(shape,seed,repeats=2400):
    rng = np.random.default_rng(seed)
    s,n = shape
    seeds = rng.multinomial(s,np.full(s,1./s),size=repeats).astype(float)
    blocks = rng.multinomial(n,np.full(n,1./n),size=repeats).astype(float)
    return seeds,blocks


def resample(x,draws):
    points = x.shape[-1]
    seeds,blocks = draws
    x = x.transpose((1,0,2)).reshape(x.shape[1],-1)
    v = (blocks@x).reshape(len(blocks),seeds.shape[1],points)
    return (v*seeds[:,:,None]).sum(1)


def study(dataset, frozen, test, data):
    fields = test['fields']
    base = data[frozen['hosts'][0],'static'][frozen['seeds'][0]]
    cases = set_cases(base.keys())
    methods = frozen['methods']
    rows, comparisons = [],[]
    for number,(name,components) in enumerate(cases):
        width = 1 if dataset == 'synthetic' else 7
        indices = np.arange(0,len(base[components[0]]),width)
        draws = bootstrap_weights((len(frozen['seeds']),len(indices)),992178+number)
        for host in frozen['hosts']:
            points, sampled = {},{}
            for method in methods:
                seeds = data[host,method]
                # Seoul sites share the same physical clock, so resample their time
                # blocks jointly to preserve city-wide correlation within each block.
                values = np.stack([sum(seeds[s][k].astype(float) for k in components) for s in frozen['seeds']])
                reduced = np.add.reduceat(values,indices,axis=1)
                row = values.sum(axis=(0,1))
                score, boot = rmse(row), rmse(resample(reduced,draws))
                points[method],sampled[method] = score,boot
                params = frozen['weights'][f'{host}_{method}_{frozen["seeds"][0]}.pt']['parameters']
                for j,field in enumerate(fields):
                    n = round(row[j*2+1]/len(seeds))
                    rows.append(dict(dataset=dataset,host=host,case=name,method=method,metric=field,
                                     value=numeric(score[j]),ci=interval(boot[:,j]) if n else None,
                                     points=n,episodes=sum(len(base[k]) for k in components),adapter_params=params))
            if dataset == 'transfer' and len(components) == 1:
                continue
            nominal = points['reversible']
            rev = sampled['reversible']
            for method in methods:
                if method == 'reversible':
                    continue
                ref = points[method]
                boot = sampled[method]
                with np.errstate(divide='ignore',invalid='ignore'):
                    relative = 100.*(nominal/ref-1.)
                    difference = 100.*(rev/boot-1.)
                for j,field in enumerate(fields):
                    if np.isfinite(relative[j]):
                        comparisons.append(dict(dataset=dataset,host=host,case=name,reference=method,metric=field,
                                                delta=float(relative[j]),ci=interval(difference[:,j])))
    return rows,comparisons


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    collected = {'stats':[],'paired':[],'locks':{}}
    for dataset in ('synthetic','transfer'):
        source,ledger,runs = collect(a.runs/dataset)
        stats,paired = study(dataset,source,ledger,runs)
        collected['stats'].extend(stats)
        collected['paired'].extend(paired)
        collected['locks'][dataset] = dict(source=source['source'],real=ledger['data'],
                                           seal_sha=ledger['seal'],score_count=len(ledger['results']),
                                           gpu=source['device'],torch=source['torch'])
    (a.out/'statistics.json').write_text(json.dumps(collected,allow_nan=False,separators=(',',':')),encoding='utf-8')
    with (a.out/'statistics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        columns = ['dataset','host','case','method','metric','value','ci_025','ci_975','points','episodes','adapter_params']
        writer = csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        for record in collected['stats']:
            row = record.copy()
            row['ci_025'],row['ci_975'] = row.pop('ci') or (None,None)
            writer.writerow(row)


if __name__ == '__main__':
    main()
