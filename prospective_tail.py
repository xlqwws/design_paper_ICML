"""Exploratory sensitivity after the locked run. Score beyond finite reference ranks."""
from run_prospective import ROOT,argparse,Path,np,torch,json,verify,digest,windows,raw_scores,stats,dump,ConformalCalibrator

def extrapolated(x,ref):
    ref=np.sort(ref)
    alpha=.1
    threshold=np.quantile(ref,1-alpha)
    tail=ref[ref>threshold]-threshold
    spread=np.quantile(ref,.75)-np.quantile(ref,.25)
    # A floor prevents a single tied cluster from assigning infinite weight.
    scale=max(float(tail.mean()) if len(tail) else 0, .1*spread, 1e-4)
    r=(1+len(ref)-np.searchsorted(ref,x,'left'))/(len(ref)+1)
    base=-np.log(r)
    excess=-np.log(alpha)+np.maximum(0,x-threshold)/scale
    return np.where(x>threshold,excess,base)

def candidate(ref,data):
    raw={}
    for k,v in data.items():
        cols=[]
        for x,r in zip(v.T,ref[k].T):
            p=extrapolated(x,r)
            if k!='activity':
                q=extrapolated(-x,-r)
                p=np.maximum(0,np.maximum(p,q)-np.log(2))
            cols.append(p)
        arr=np.column_stack(cols)
        raw[k]=arr.max(1) if k=='activity' else arr.mean(1)
    # Average scores after a monotone stabilizer, so a single extrapolation
    # can raise an alert without fully eclipsing the other evidence.
    raw['liquid_activity']=(np.log1p(raw['activity'])+np.log1p(raw['liquid']))*.5
    return raw

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();cfg=json.loads((ROOT/'configs/prospective.json').read_text())
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    verify(a,cfg)
    n=3600//cfg['bin_seconds']
    with np.load(a.out/'source_folds.npz') as z:
        cal_source=z['cal']
    with np.load(a.input/'iscx_labels.npz') as z:
        pre={k:z[k][:4*n] for k in z.files}
    from run_prospective import clean_windows
    cal_target,_=clean_windows(np.load(a.input/'iscx_features.npy')[:4*n],pre,2*n,4*n,cfg['window'])
    models={};rows=[]
    for mode,cal in [('source',cal_source),('target',cal_target)]:
        with np.load(a.out/f'commission_{mode}.npz') as z:
            ref={k[4:]:z[k] for k in z.files if k.startswith('ref_')}
            normal=z['fit']
        sc=candidate(ref,raw_scores(a,cfg,normal,cal))
        models[mode]=(ref,normal,sc)
    dump(a.out/'tail_manifest.json',dict(exploratory=True,script_sha256=digest(Path(__file__)),source_model_sha256=digest(a.out/'frozen.json'),
        fit='upper 10% exponential excess with IQR floor',notes='Architecture and source weights unchanged. Candidate designed after inspecting main outcomes.'))
    for day in [cfg['hoic_day']]+cfg['late_days']+['iscx']:
        x=np.load(a.input/(day+'_features.npy'))
        start=4*n if day=='iscx' else 0
        q,end,_=windows(x,start,len(x),cfg['window'])
        saved={}
        for mode in ('source','target') if day=='iscx' else ('source',):
            ref,normal,cal=models[mode]
            val=candidate(ref,raw_scores(a,cfg,normal,q))
            for k,v in val.items():
                for label,alpha in [('nominal',.01),('conservative',.005)]:
                    threshold=ConformalCalibrator(alpha).fit(cal[k])
                    alert=(threshold.predict(v)==1)&(q[:,-1,0]>0)
                    key=f'{mode}__{k}__{label}'
                    saved[key+'_score']=v
                    saved[key+'_alert']=alert
        np.savez_compressed(a.out/(day+'_tail_ledger.npz'),bin=end,**saved)
        with np.load(a.input/(day+'_labels.npz')) as z:
            y={k:z[k][end] for k in z.files}
        for key,value in saved.items():
            if not key.endswith('_score'):continue
            mode,kind,policy=key[:-6].split('__')
            rows.append(dict(day=day,commission=mode,method=kind,policy=policy,
                             **stats(y,saved[key[:-6]+'_alert'],value,end)))
    dump(a.out/'tail_results.json',rows)
if __name__=='__main__':main()

