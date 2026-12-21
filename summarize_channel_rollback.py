"""Join new forecasts to preserved comparator ledgers and bootstrap paired scores."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from summarize_qualified import aggregate,read,sha


def read_arrays(root,site):
    folder=root/site
    ledger=read(folder/'test_ledger.json')
    seal=read(root/'seal.json')
    assert sha(root/'seal.json')==ledger['seal']
    group=seal['groups'][site]
    result=defaultdict(lambda: defaultdict(dict))
    for filename,h in ledger['outputs'].items():
        p=folder/filename
        assert sha(p)==h
        host,rest=p.stem.split('_',1); method,seed=rest.rsplit('_',1)
        with np.load(p) as f:
            records={k:f[k] for k in f.files}
        assert all(a.ndim==2 and np.isfinite(a).all() and (a>=0).all() for a in records.values())
        result[host][method][int(seed)]=records
    return result,group,ledger


def aligned(data,methods,seeds):
    assert set(data)==set(methods)
    first=next(iter(data.values()))
    for observations in data.values():
        assert set(observations)==set(seeds)
        for s,values in observations.items():
            assert set(values)==set(first[s])
            for case,points in values.items():
                np.testing.assert_array_equal(points[:,1:8:2],first[s][case][:,1:8:2])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--channel',type=Path,required=True)
    p.add_argument('--joint',type=Path,required=True)
    p.add_argument('--dev',type=Path,required=True)
    p.add_argument('--synthetic',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    current=read(a.channel/'seal.json')
    controls=read(a.joint/'seal.json')
    rows=[]; development=[]; provenance={}
    for site,setup in current['groups'].items():
        if site=='synthetic' and a.synthetic:
            continue
        ledgers,model,meta=read_arrays(a.channel,site)
        counts=len(meta['outputs']); source=meta['source']; joined=()
        if site!='synthetic':
            reference,control,other=read_arrays(a.joint,site)
            assert source==other['source'] and control['parent_seal']==model['parent_seal']
            assert {k:v['sha'] for k,v in control['model']['weights'].items()}=={
                k:v['sha'] for k,v in model['model']['weights'].items()}
            joined=tuple(controls['methods']); counts+=len(other['outputs'])
            for h in ledgers:
                ledgers[h].update(reference[h])
        methods=(*current['physical_methods'],*joined) if site!='synthetic' else current['synthetic_methods']
        assert set(ledgers)==set(setup['hosts'])
        for host,entries in ledgers.items():
            seeds=model['model']['seeds']
            aligned(entries,methods,seeds)
            rows.extend(dict(site=site,host=host,**r) for r in
                        aggregate(site,entries,source,seeds,current['metrics'],'channel_gate'))
        provenance[site]=dict(source=source,outputs=counts,seal=meta['seal'])
    if a.synthetic:
        holdout=read(a.synthetic/'seal.json')
        assert not holdout['development'] and set(holdout['groups'])=={'synthetic'}
        ledgers,model,meta=read_arrays(a.synthetic,'synthetic')
        reference=current['groups']['synthetic']['model']
        assert model['model']['seeds']==reference['seeds']
        assert {k:v['sha'] for k,v in model['model']['weights'].items()}=={
            k:v['sha'] for k,v in reference['weights'].items()}
        methods=holdout['synthetic_methods']
        for host,entries in ledgers.items():
            seeds=model['model']['seeds']
            aligned(entries,methods,seeds)
            rows.extend(dict(site='synthetic',host=host,**r) for r in
                        aggregate('synthetic',entries,meta['source'],seeds,current['metrics'],'channel_gate'))
        provenance['synthetic']=dict(source=meta['source'],outputs=len(meta['outputs']),seal=meta['seal'])
    checks,base,dev=read_arrays(a.dev,'synthetic')
    dev_seal=read(a.dev/'seal.json')
    assert dev_seal['development']
    current_model=current['groups']['synthetic']['model']
    dev_model=base['model']
    assert current_model['seeds']==dev_model['seeds']
    assert {k:v['sha'] for k,v in current_model['weights'].items()}=={
        k:v['sha'] for k,v in dev_model['weights'].items()}
    for host,methods in checks.items():
        seeds=base['model']['seeds']
        aligned(methods,dev_seal['synthetic_methods'],seeds)
        development.extend(dict(site='development',host=host,**r) for r in
                           aggregate('synthetic',methods,dev['source'],seeds,current['metrics'],'full'))
    run_ids=dict(physical=current['run_id'])
    if a.synthetic:
        run_ids['synthetic']=holdout['run_id']
    result=dict(rows=rows,meta=provenance,development=development,
                run_id=' + '.join(run_ids.values()),run_ids=run_ids)
    (a.out/'statistics.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    with (a.out/'statistics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows([*rows,*development])


if __name__=='__main__':
    main()
