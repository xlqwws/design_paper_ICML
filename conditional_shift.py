"""Condition the conformal threshold on a prespecified flow morphology stratum."""
from run_shift import ROOT,FLOW,read,write,argparse,Path,np,json,ConformalCalibrator
from analyze_shift import aggregation
from sklearn.metrics import average_precision_score

def stratum(x):
    # Packet direction and any forward payload are observed before an alert.
    a=x[:,-1,FLOW.index('bwd_packets')]
    b=x[:,-1,FLOW.index('fwd_bytes')]
    s=(a>0).astype(int)+2*(b>0).astype(int)
    s[~np.isfinite(a)|~np.isfinite(b)]=4
    return s

def one(score,cal,g,rg,y,alpha=.01):
    threshold=np.full(len(g),np.inf)
    pooled=ConformalCalibrator(alpha).fit(cal)
    for k in range(5):
        local=cal[rg==k]
        if len(local):
            threshold[g==k]=ConformalCalibrator(alpha).fit(local).threshold_
    cond=score>threshold
    std=pooled.predict(score)
    return cond,std

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    cfg=json.loads((ROOT/'configs/shift.json').read_text())
    rows=[]
    for tar in cfg['domains']:
        data=read(a.input/(tar+'.npz'),FLOW)
        for src in cfg['domains']:
            folder=a.out/src
            with np.load(folder/(tar+'_split.npz')) as d:
                ix=d['target_test'];ca=d['target_threshold']
            group,ref=stratum(data['x'][ix]),stratum(data['x'][ca])
            y=data['y'][ix]
            hoic=np.char.find(data['family'][ix],'HOIC')>=0
            cap=data['capture'][ix]
            neg_hoic=(y==0)&np.isin(cap,cap[hoic])
            for seed in cfg['seeds']:
                with np.load(folder/f'rank_liquid_{seed}_{tar}.npz') as d:
                    for mode in ['both','model_only','concentration']:
                        key='target_rank__'+mode
                        q,cal=d[key],d[key+'__cal']
                        cond,std=one(q,cal,group,ref,y)
                        for name,p in [('pooled',std),('conditional',cond)]:
                            rows.append(dict(source=src,target=tar,seed=seed,mode=mode,threshold=name,
                                far=float(p[y==0].mean()),recall=float(p[y==1].mean()),
                                hoic_recall=float(p[hoic].mean()) if hoic.any() else None,
                                hoic_file_far=float(p[neg_hoic].mean()) if neg_hoic.any() else None,
                                n_cal=len(cal),strata_cal=np.bincount(ref,minlength=5).tolist()))
    write(a.out/'conditional_rows.json',rows)
    write(a.out/'conditional_summary.json',aggregation(rows,['source','target','mode','threshold'],
                                                        ['far','recall','hoic_recall','hoic_file_far','n_cal']))
if __name__=='__main__':main()

