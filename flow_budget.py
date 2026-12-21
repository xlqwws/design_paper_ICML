"""Prespecified alert-budget extension using recorded normal flow exposure."""
from run_prospective import argparse,Path,ROOT,json,np,verify,dump,digest,clean_windows,stats,ConformalCalibrator
from datetime import datetime,timezone

def weighted_cut(score,weight,alpha):
    order=np.argsort(score,kind='stable')
    s,w=score[order],weight[order]
    assert np.isfinite(s).all() and np.isfinite(w).all() and (w>0).all()
    idx=min(len(s)-1,np.searchsorted(np.cumsum(w),(1-alpha)*w.sum()))
    return float(s[idx])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=['lock','evaluate'],required=True)
    a=p.parse_args();cfg=json.loads((ROOT/'configs/prospective.json').read_text())
    verify(a,cfg)
    stamp=a.out/'flow_budget_frozen.json'
    cutpoints=a.out/'flow_budget_thresholds.json'
    if a.stage=='lock':
        assert not stamp.exists()
        dump(stamp,dict(utc=datetime.now(timezone.utc).isoformat(),script=digest(Path(__file__)),
            source_frozen=digest(a.out/'frozen.json'),rule='max of .005 bin conformal and .005 flow-weighted empirical tail',
            confirmatory_scope='secondary operating point announced before evaluation metrics'))
        return
    frozen=json.loads(stamp.read_text())
    assert frozen['script']==digest(Path(__file__)) and frozen['source_frozen']==digest(a.out/'frozen.json')
    n=3600//cfg['bin_seconds']
    with np.load(a.out/'source_folds.npz') as z:source=np.rint(np.expm1(z['cal'][:,-1,0])).astype(int)
    with np.load(a.input/'iscx_labels.npz') as z:
        lab={k:z[k][:4*n] for k in z.files}
    x=np.load(a.input/'iscx_features.npy')[:4*n]
    _,idx=clean_windows(x,lab,2*n,4*n,cfg['window'])
    target=lab['n'][idx]
    threshold={}
    for side,w in [('source',source),('target',target)]:
        threshold[side]={}
        with np.load(a.out/f'commission_{side}.npz') as z:
            for key in z.files:
                if not key.startswith('cal_'):continue
                s=z[key]
                assert len(s)==len(w)
                t=max(weighted_cut(s,w,cfg['conservative_alpha']),ConformalCalibrator(cfg['conservative_alpha']).fit(s).threshold_)
                threshold[side][key[4:]]=float(t) if np.isfinite(t) else None
    dump(cutpoints,threshold)
    rows=[]
    for day in [cfg['hoic_day']]+cfg['late_days']+['iscx']:
        with np.load(a.out/(day+'_ledger.npz')) as z:
            end=z['bin']
            dd={}
            for tag,methods in threshold.items():
                for method,threshold_value in methods.items():
                    k=f'{tag}__{method}__conservative_score'
                    if k in z:
                        dd[(tag,method)]=(z[k],(z[k]>threshold_value)&z['active'] if threshold_value is not None else np.zeros(len(end),bool))
        np.savez_compressed(a.out/f'{day}_flow_budget_alarms.npz',**{f'{tag}__{method}': b for (tag,method),(_,b) in dd.items()})
        with np.load(a.input/(day+'_labels.npz')) as z:
            y={k:z[k][end] for k in z.files}
        rows.extend(dict(day=day,commission=tag,method=method,**stats(y,alarm,score,end)) for (tag,method),(score,alarm) in dd.items())
    dump(a.out/'flow_budget_results.json',rows)
if __name__=='__main__':main()

