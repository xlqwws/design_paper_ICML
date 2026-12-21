"""Exploratory ISCX replay of a fixed delayed benign-feedback rule."""
from run_prospective import ROOT,argparse,Path,np,torch,json,verify,stats,dump,ConformalCalibrator,clean_windows,evidence,raw_scores,digest
from prospective_tail import candidate

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();cfg=json.loads((ROOT/'configs/prospective.json').read_text())
    verify(a,cfg)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    units=3600//cfg['bin_seconds']
    with np.load(a.input/'iscx_labels.npz') as z:
        full=dict(z)
    x=np.load(a.input/'iscx_features.npy')
    cal,_=clean_windows(x[:4*units],{k:v[:4*units] for k,v in full.items()},2*units,4*units,cfg['window'])
    archive=a.out/'commission_target.npz'
    with np.load(archive) as z:
        refs={k[4:]:z[k] for k in z.files if k.startswith('ref_')}
        ref_outputs=raw_scores(a,cfg,z['fit'],cal)
    sources={'finite':(a.out/'iscx_ledger.npz',evidence(refs,ref_outputs)),
             'tail':(a.out/'iscx_tail_ledger.npz',candidate(refs,ref_outputs))}
    rows=[];ledger={}
    for method,(file,reference) in sources.items():
        with np.load(file) as z:
            end=z['bin']; active=full['n'][end]>0
            for key in ('liquid_activity','liquid','gru','activity'):
                s=z['target__'+key+'__conservative_score']
                y={k:v[end] for k,v in full.items()}
                init=reference[key]
                for delay in (30,60):
                    delay_bins=delay*60//cfg['bin_seconds']
                    memory=2*units
                    update_every=10*60//cfg['bin_seconds']
                    thresholds=np.full(len(end),np.inf)
                    n=[]
                    for left in range(0,len(end),update_every):
                        cutoff=end[left]-delay_bins
                        # Ground truth simulates a perfect analyst review available only after delay.
                        known=(end<cutoff)&(end>=cutoff-memory)&active&(y['positives']==0)
                        observed=s[known]
                        if len(observed)<200:observed=init
                        thresholds[left:left+update_every]=ConformalCalibrator(.005).fit(observed).threshold_
                        n.append(len(observed))
                    alarm=(s>thresholds)&active
                    r=stats(y,alarm,s,end)
                    rows.append(dict(score=method,method=key,delay_minutes=delay,review='simulated fully observed benign labels',
                                     minimum_reference=min(n),**r))
                    ledger[f'{method}__{key}__{delay}']=alarm
    np.savez_compressed(a.out/'iscx_feedback_ledger.npz',bin=end,**ledger)
    dump(a.out/'feedback_results.json',rows)
if __name__=='__main__':main()

