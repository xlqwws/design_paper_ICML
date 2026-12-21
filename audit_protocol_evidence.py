"""Rebuild frozen two-branch decisions and paired time-block uncertainty."""
import argparse
import json
from pathlib import Path

import numpy as np

from external_flow_validation import save, sha
from run_distribution import load, nullable, prepare_fit
from run_protocol_evidence import BRANCHES, CFG, ROOT, above


def paired_interval(left, right, positive, blocks):
    _, idx = np.unique(blocks, axis=0, return_inverse=True)
    size = int(idx.max()) + 1
    weights = np.random.default_rng(112).multinomial(size, np.full(size, 1/size), size=1200)
    result = {}
    for name, eligible in [('recall', positive), ('far', ~positive)]:
        diff = left.astype(int) - right.astype(int)
        den = weights @ np.bincount(idx, weights=eligible, minlength=size)
        num = weights @ np.bincount(idx, weights=eligible * diff, minlength=size)
        result[name] = dict(delta=float(diff[eligible].mean()),
                            interval=np.quantile(num[den>0]/den[den>0],[.025,.975]).tolist())
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, default=Path('work/protocol_data'))
    p.add_argument('--previous', type=Path, default=Path('work/local_run'))
    a = p.parse_args()
    fit = json.loads((a.out/'fit.json').read_text())
    seal = json.loads((a.out/'seal.json').read_text())
    test = json.loads((a.out/'test_lock.json').read_text())
    assert sha(a.out/'seal.json')==test['seal']
    assert sha(a.out/'fit.json')==seal['weights']
    assert sha(a.previous/'seal.json')==seal['parent']
    assert sha(a.out/'calibration.npz')==seal['scores']
    assert all(sha(ROOT/k)==v for k,v in fit['code'].items())
    assert all(sha(a.out/k)==v for k,v in fit['artifacts'].items())
    assert all(sha(Path(k))==v for k,v in fit['inputs'].items())
    rows = json.loads((a.out/'results.json').read_text())
    cal = load(a.out/'calibration.npz')
    for scope,rule in seal['scopes'].items():
        assert all(sha(Path(k))==v for k,v in rule['inputs'].items())
        blocks = [{k:cal[f'{scope}__{i}__{k}'] for k in BRANCHES} for i in range(4)]
        cut,_ = prepare_fit(None,blocks,CFG['extra_alpha'])
        assert {k:nullable(v) for k,v in cut['worst_batch'].items()}==rule['branch']
    paired=[]
    decisions=0
    for site,h in test['inputs'].items():
        path=a.data/(site+'.npz')
        assert sha(path)==h
        d=load(path)
        for scope in ('source','industrial') if site.startswith('iiot') else ('source',):
            z=load(a.out/f'{site}_{scope}.npz')
            name={'iiot_udp_mixed':'iiot_udp','iiot_fragment_mixed':'iiot_fragment'}.get(site,site)
            old=load(a.previous/f'{name}_{scope}.npz')
            ix=z['rows']
            np.testing.assert_array_equal(old['rows'],ix)
            threshold=seal['scopes'][scope]
            base=above(old['knn'],threshold['anchors']['knn'])
            np.testing.assert_array_equal(base,z['alarm__knn'])
            np.testing.assert_array_equal(above(old['liquid'],threshold['anchors']['liquid']),z['alarm__previous_liquid'])
            for k in BRANCHES:
                alarms=base|above(z[k],threshold['branch'][k])
                np.testing.assert_array_equal(alarms,z['alarm__'+k])
            np.testing.assert_array_equal(above(z['liquid'],threshold['branch']['liquid']),z['alarm__only_protocol'])
            y=d['attack'][ix]
            mix=d['mixed'][ix]
            group=d['capture'][ix]
            coords=np.column_stack((group,d['time'][ix]//60000000))
            for r in rows:
                if r['site']!=site or r['scope']!=scope:
                    continue
                use=mix if r['capture']==-1 else mix&(group==r['capture'])
                alarm=z['alarm__'+r['method']]
                assert r['fp']==int((alarm&~y&use).sum()) and r['tp']==int((alarm&y&use).sum())
                decisions+=1
            for method in ('knn','raw','point','gru'):
                paired.append(dict(site=site,scope=scope,reference=method,
                    **paired_interval(z['alarm__liquid'][mix],z['alarm__'+method][mix],y[mix],coords[mix])))
    assert decisions==len(rows)
    save(a.out/'paired.json',paired)
    save(a.out/'audit.json',dict(decisions=decisions,thresholds=len(BRANCHES)*len(seal['scopes']),
         anchors_exact=True,artifacts={f.name:sha(f) for f in a.out.iterdir() if f.is_file() and f.name!='audit.json'}))
    print('Audit',decisions,'capture and model rows',flush=True)


if __name__=='__main__':
    main()
