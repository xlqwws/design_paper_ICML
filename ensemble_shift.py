"""Cross-source ensembles with aligned normal support and identical operating points."""
from run_shift import ROOT,write,argparse,Path,np,json,ConformalCalibrator,metric
from analyze_shift import aggregation

def align(arrays):
    common=arrays[0]
    for q in arrays[1:]:
        common=np.intersect1d(common,q)
    indices=[]
    for q in arrays:
        order=np.argsort(q)
        at=order[np.searchsorted(q[order],common)]
        assert np.array_equal(q[at],common)
        indices.append(at)
    return common,indices

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    cfg=json.loads((ROOT/'configs/shift.json').read_text())
    rows=[]
    for target in cfg['domains']:
        others=[s for s in cfg['domains'] if s!=target]
        arrays=[dict(np.load(a.out/s/(target+'_split.npz'))) for s in others]
        idx,te=align([d['target_test'] for d in arrays])
        cal,ca=align([d['target_threshold'] for d in arrays])
        with np.load(a.input/(target+'.npz')) as d:
            y=d['y'][idx]
        for seed in cfg['seeds']:
            for regime in ('threshold_only','target_rank'):
                original=[]
                for i,source in enumerate(others):
                    with np.load(a.out/source/f'rank_liquid_{seed}_{target}.npz') as d:
                        n=d[regime+'__both__cal'][ca[i]]
                        s=d[regime+'__both'][te[i]]
                    original.append((n,s))
                for which in ('mean','min','max')+tuple(others):
                    if which in others:
                        nc,st=original[others.index(which)]
                    else:
                        reducer={'mean':np.mean,'min':np.min,'max':np.max}[which]
                        nc=reducer([x[0] for x in original],axis=0)
                        st=reducer([x[1] for x in original],axis=0)
                    cc=ConformalCalibrator(.01).fit(nc)
                    rows.append(dict(target=target,seed=seed,regime=regime,method=which,n_cal=len(nc),**metric(y,st,cc)))
        print(target,len(idx),len(cal),flush=True)
    write(a.out/'ensemble_rows.json',rows)
    write(a.out/'ensemble_summary.json',aggregation(rows,['target','regime','method'],['ap','auc','recall','far','n','n_pos','n_cal','empirical_recall_fpr01']))
if __name__=='__main__':main()

