"""Replay threshold artifacts and evaluate a later normal session without recalibration."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from external_flow_validation import save, sha
from run_multiscale import fit_scale, gpu, distance
from run_shift import Rank
from run_distribution import (ROOT, Scorer, capture_pack, chrono, load, nullable,
                              prepare_fit, sample, verify)


def verify_thresholds(a, cfg):
    n = 0
    for prefix in ('source', 'udp_1', 'udp_10', 'udp_60', 'external'):
        record = json.loads((a.out / f'{prefix}_thresholds.json').read_text())
        z = load(a.out / f'{prefix}_cal_scores.npz')
        cal = [{} for _ in record['batches']]
        for name, value in z.items():
            i, method = name.split('__')
            cal[int(i)][method] = value
        cuts, batches = prepare_fit(None, cal, cfg['alpha'])
        for k, values in batches.items():
            assert [nullable(x) for x in values] == record['by_batch'][k]
        for policy, limits in cuts.items():
            for key,value in limits.items():
                assert nullable(value) == record['cutoffs'][policy][key]
                n += 1
    return n


def verify_decisions(a):
    rows = json.loads((a.out/'development.json').read_text()) + json.loads((a.out/'external.json').read_text())
    cache = {}
    for r in rows:
        if r['site'] == 'external':
            name = 'external_holdout'
            target = a.external/'test.npz'
        elif r['site'] == 'udp_development':
            name = f"udp_{r['precision']}_udp_lag"
            target = a.data/'udp_lag.npz'
        else:
            name = f"source_{r['test']}"
            target = a.data/(r['test']+'.npz')
        if name not in cache:
            scores = load(a.out/(name+'_scores.npz'))
            ix = scores['row']
            d = load(target)
            cache[name] = (scores,d['attack'][ix],d.get('mixed',np.zeros(len(d['attack']),bool))[ix])
        scores, truth, mixed = cache[name]
        selected = mixed if r['fold']=='mixed' else np.ones(len(truth),bool)
        label = truth[selected]
        q = r['cutoff'] if r['cutoff'] is not None else np.inf
        vote = scores[r['method']][selected] > q
        assert r['benign']==int((~label).sum()) and r['fp']==int((vote & ~label).sum())
        if r.get('recall') is not None:
            assert r['attacks']==int(label.sum()) and r['tp']==int((vote & label).sum())
    return len(rows)


def rank_scorer(support):
    anchor = support[0]
    rank = Rank(False, gpu(anchor)[None])
    project = lambda x: rank(gpu(x)[:,None])[:,0].cpu().numpy()
    reference = project(anchor)
    return lambda x: distance(project(x), reference)


def normal_transfer(a, cfg):
    threshold = json.loads((a.out/'external_thresholds.json').read_text())['cutoffs']
    c = load(a.external/'commission.npz')
    d = load(a.external/'normal_transfer.npz')
    assert d['benign'].all()
    assert c['benign'].all() and c['time'].max() < d['time'].min()
    first = chrono(c,np.flatnonzero(c['capture']==np.min(c['capture'])))
    q = float(c['precision'])
    ref = capture_pack(c,sample(first[:len(first)//2],6000),q,cfg)
    model = Scorer(a,cfg,ref,fit_scale(ref[0]))
    rows = []
    for group in np.unique(d['capture']):
        chosen = np.flatnonzero(d['capture']==group)
        score = model(capture_pack(d,chosen,q,cfg))
        np.savez_compressed(a.out/f'aci_normal_{group}_scores.npz',row=chosen,**score)
        for policy, limits in threshold.items():
            for method,s in score.items():
                t = limits[method] if limits[method] is not None else np.inf
                fp = int((s>t).sum())
                rows.append(dict(batch=int(group),policy=policy,method=method,fp=fp,benign=len(s),far=fp/len(s)))
    save(a.out/'normal_transfer.json',rows)


def rank_supplement(a, cfg):
    # Rank distances limit the influence of sensor-specific numeric magnitudes.
    # Combine with the sealed multiscale VAE scores using a fixed robust tail transform.
    from external_flow_validation import assess
    jobs = []
    for d,site,prefix in [(load(a.data/'udp_lag.npz'),'udp_lag','udp_1'),
                          (load(a.external/'test.npz'),'aci','external')]:
        if site == 'udp_lag':
            c = d
            support,*cal = np.array_split(chrono(d,np.flatnonzero(d['benign'] & d['earlier'])),3)
            file = 'udp_1_udp_lag_scores.npz'
        else:
            c = load(a.external/'commission.npz')
            groups = [chrono(c,np.flatnonzero(c['capture']==x)) for x in np.unique(c['capture'])]
            first = groups[0]
            support = sample(first[:len(first)//2],6000)
            cal = [sample(x,18000) for x in [first[len(first)//2:],*groups[1:]]]
            file = 'external_holdout_scores.npz'
        jobs.append((site,prefix,c,d,support,cal,file))
    results = []
    for site,prefix,c,d,support,cal,file in jobs:
        z = load(a.out/file)
        ix = z['row']
        raw = load(a.out/f'{prefix}_cal_scores.npz')
        ranks = rank_scorer((c['x'][support],))
        ref_r = ranks(c['x'][support])
        cal_rank = [ranks(c['x'][x]) for x in cal]
        cal_v = [raw[f'{i}__liquid'] for i in range(len(cal))]
        sub = np.arange(len(cal_rank[0])) % 4 == 0
        norms = [np.quantile(ref_r,[.5,.9]),np.quantile(cal_v[0][sub],[.5,.9])]
        tail = lambda s,q: np.log1p(np.maximum(0,(s-q[0])/max(float(q[1]-q[0]),.02)))
        combine = lambda r,s: .5*(tail(r,norms[0])+tail(s,norms[1]))
        cals = [dict(knn_rank=r,liquid_rank=combine(r,s)) for r,s in zip(cal_rank,cal_v)]
        cals[0] = {k:v[~sub] for k,v in cals[0].items()}
        cuts, _ = prepare_fit(None,cals,cfg['alpha'])
        save(a.out/f'{site}_rank_thresholds.json', {p:{k:nullable(v) for k,v in s.items()} for p,s in cuts.items()})
        rank = ranks(d['x'][ix])
        score = {'knn_rank':rank,'liquid_rank':combine(rank,z['liquid'])}
        np.savez_compressed(a.out/f'{site}_rank_scores.npz',row=ix,**score)
        truth = d['attack'][ix]
        block = np.column_stack((d['capture'][ix],d['time'][ix]//300000000))
        selected = d['mixed'][ix] if site=='aci' else np.ones(len(ix),bool)
        for policy,l in cuts.items():
            for method,s in score.items():
                pred=s[selected]>l[method]
                results.append(dict(site=site,policy=policy,method=method,
                    **assess(s[selected],truth[selected],pred,block[selected])))
    save(a.out/'rank_supplement.json',results)


def main():
    p = argparse.ArgumentParser()
    for name in ('data','out','external'):
        p.add_argument('--'+name,type=Path,required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    cfg = json.loads((ROOT/'configs/distribution.json').read_text())
    verify(a,cfg)
    threshold_checks = verify_thresholds(a,cfg)
    decision_checks = verify_decisions(a)
    save(a.out/'supplement_protocol.json',dict(code=sha(Path(__file__)),
        rank='point ECDF 12-NN and fixed equal fusion with VAE, held-out scores for exploratory confirmation',
        normal='Nov 3 native ACI capture split by medium and halfday under Oct 31 fixed thresholds'))
    normal_transfer(a,cfg)
    rank_supplement(a,cfg)
    save(a.out/'audit.json',dict(threshold_checks=threshold_checks,decision_checks=decision_checks,
        external_capture_audit=sha(a.external/'capture_audit.json'),
        next_normal_input=sha(a.external/'normal_transfer.npz'),
        artifacts={f.name:sha(f) for f in a.out.iterdir() if f.is_file() and f.name!='audit.json'}))
    print('Verified',threshold_checks,'frozen thresholds and',decision_checks,'decision rows',flush=True)


if __name__ == '__main__':
    main()
