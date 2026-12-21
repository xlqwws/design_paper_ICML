"""Audit exact checkpoint/episode pairing and estimate paired 95% intervals."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from summarize_reversible_liquid import bootstrap_weights, interval, numeric, read, resample, rmse, sha


def load(root,prev):
    frozen=read(root/'seal.json'); tested=read(root/'test_ledger.json')
    assert sha(root/'seal.json')==tested['seal'] and sha(prev/'seal.json')==frozen['base_seal']
    assert len(tested['results'])==len(frozen['hosts'])*len(frozen['seeds'])*len(frozen['methods'])
    for k,meta in frozen['weights'].items():
        assert sha((prev if meta.get('external') else root)/k)==meta['sha']
    cases={}; metrics=defaultdict(dict)
    for f,digest in tested['results'].items():
        path=root/f
        assert sha(path)==digest
        host,rest=path.stem.split('_',1); method,seed=rest.rsplit('_',1)
        with np.load(path) as x:
            tables={k:x[k] for k in x.files}
        for name,a in tables.items():
            assert a.shape[1]==2*len(tested['fields']) and np.isfinite(a).all() and (a>=0).all()
            if name in cases:
                np.testing.assert_array_equal(cases[name],a[:,1::2])
            else:
                cases[name]=a[:,1::2]
        metrics[host,method][int(seed)]=tables
    return frozen,tested,cases,metrics


def products(data,kind):
    outputs={k:[k] for k in data}
    if kind=='transfer':
        site_names=data.keys()
        for view in ('natural','jump','fault3','fault5','fault8','fault12','fault16'):
            outputs['India_'+view]=[k for k in site_names if k.endswith('_'+view)]
    return outputs


def study(root,prev,kind,joint=None):
    frozen,tested,masks,data=load(root,prev)
    count=len(tested['results'])
    if joint is not None:
        second,ledger,other_masks,other_data=load(joint,prev)
        assert frozen['hosts']==second['hosts'] and frozen['seeds']==second['seeds']
        assert tested['data']==ledger['data'] and tested['fields']==ledger['fields']
        assert set(masks)==set(other_masks)
        for k in masks:
            np.testing.assert_array_equal(masks[k],other_masks[k])
        data.update(other_data)
        frozen['methods']+=second['methods']
        count+=len(ledger['results'])
    observations,pairs=summarize(frozen,tested,masks,data,kind,'accumulating')
    return observations,pairs,dict(data=tested['data'],source=frozen['source'],device=frozen['device'],
                                  seal=tested['seal'],outputs=count)


def summarize(frozen,tested,masks,data,kind,target):
    cases=products(masks,kind)
    observations,pairs=[],[]
    for index,(name,units) in enumerate(cases.items()):
        assert units
        width=1 if kind=='synthetic' else 7
        begin=np.arange(0,len(masks[units[0]]),width)
        draws=bootstrap_weights((len(frozen['seeds']),len(begin)),173303+index)
        for host in frozen['hosts']:
            values,distributions={},{}
            for method in frozen['methods']:
                records=data[host,method]
                # All stations align to the same clock. Resampling synchronized
                # blocks jointly preserves cross-station dependencies.
                x=np.stack([sum(records[s][k].astype(float) for k in units) for s in frozen['seeds']])
                total=x.sum(axis=(0,1))
                estimate=rmse(total); sample=rmse(resample(np.add.reduceat(x,begin,axis=1),draws))
                values[method],distributions[method]=estimate,sample
                for j,field in enumerate(tested['fields']):
                    n=round(total[j*2+1]/len(frozen['seeds']))
                    observations.append(dict(dataset=kind,host=host,case=name,method=method,metric=field,
                                          rmse=numeric(estimate[j]),ci=interval(sample[:,j]) if n else None,
                                          points=n,episodes=sum(len(masks[k]) for k in units)))
            if kind=='transfer' and len(units)==1:
                continue
            for method in frozen['methods']:
                if method==target:
                    continue
                with np.errstate(divide='ignore',invalid='ignore'):
                    effects=100.*(values[target]/values[method]-1.)
                    samples=100.*(distributions[target]/distributions[method]-1.)
                for j,field in enumerate(tested['fields']):
                    if np.isfinite(effects[j]):
                        pairs.append(dict(dataset=kind,host=host,case=name,reference=method,metric=field,
                                          delta=float(effects[j]),ci=interval(samples[:,j])))
    return observations,pairs


def retreat_study(root,old,robust,kind):
    phase,ledger=read(root/'seal.json'),read(root/'test_ledger.json')
    assert sha(root/'seal.json')==ledger['seal']
    assert phase['source_seal']==sha(old/'seal.json') and phase['robust_seal']==sha(robust/'seal.json')
    assert len(ledger['results'])==len(phase['methods'])*len(phase['hosts'])*len(phase['seeds'])
    masks={}; data=defaultdict(dict)
    for n,digest in ledger['results'].items():
        path=root/n
        assert sha(path)==digest
        host,rest=path.stem.split('_',1); method,seed=rest.rsplit('_',1)
        with np.load(path) as stored:
            values={k:stored[k] for k in stored.files}
        for case,outputs in values.items():
            assert np.isfinite(outputs).all() and (outputs>=0).all()
            received=outputs[:,1::2]
            if case in masks:
                np.testing.assert_array_equal(masks[case],received)
            masks[case]=received
        data[host,method][int(seed)]=values
    rows,pairs=summarize(phase,ledger,masks,data,kind,'retreat')
    return rows,pairs,dict(data=ledger['data'],outputs=len(ledger['results']))


def csv_write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        keys=('dataset','host','case','method','metric','rmse','ci_025','ci_975','points','episodes')
        writer=csv.DictWriter(f,fieldnames=keys); writer.writeheader()
        for r in rows:
            r=r.copy(); r['ci_025'],r['ci_975']=r.pop('ci') or (None,None)
            writer.writerow(r)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--joint',type=Path)
    p.add_argument('--retreat',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    result={'rows':[],'paired':[],'provenance':{}}
    for kind in ('synthetic','transfer'):
        rows,pairs,info=study(a.runs/kind,a.previous/kind,kind,a.joint/kind if a.joint else None)
        result['rows'].extend(rows); result['paired'].extend(pairs); result['provenance'][kind]=info
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'statistics.json').write_text(json.dumps(result,separators=(',',':'),allow_nan=False),encoding='utf-8')
    csv_write(a.out/'statistics.csv',result['rows'])
    if a.retreat:
        extra={'rows':[],'paired':[],'provenance':{}}
        for kind in ('synthetic','transfer'):
            rows,pairs,info=retreat_study(a.retreat/kind,a.runs/kind,a.joint/kind,kind)
            extra['rows'].extend(rows); extra['paired'].extend(pairs); extra['provenance'][kind]=info
        (a.out/'retreat.json').write_text(json.dumps(extra,separators=(',',':'),allow_nan=False),encoding='utf-8')
        csv_write(a.out/'retreat.csv',extra['rows'])


if __name__=='__main__':
    main()
