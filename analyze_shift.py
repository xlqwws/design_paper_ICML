"""Fail-closed summaries and shared-window paired comparisons to the previous detector."""
from run_shift import ROOT,write,argparse,Path,np,json,ConformalCalibrator
from sklearn.metrics import average_precision_score,roc_curve
from collections import defaultdict

def aggregation(rows,groups,fields):
    bins=defaultdict(list)
    for row in rows:
        bins[tuple(row[k] for k in groups)].append(row)
    out=[]
    for k,vals in bins.items():
        r=dict(zip(groups,k),runs=len(vals))
        for field in fields:
            v=[a[field] for a in vals if a.get(field) is not None]
            if v:
                r[field]=float(np.mean(v))
                if len(v)>1:r[field+'_std']=float(np.std(v,ddof=1))
        out.append(r)
    return out

def compare(y,a,b,block):
    # Compute paired AP differences with shared resampling weights for all seeds.
    rng=np.random.default_rng(918)
    n=int(block.max())+1
    samples=rng.multinomial(n,np.full(n,1/n),size=300)
    def prepare(s):
        idx=np.argsort(-s,kind='stable')
        end=np.r_[np.flatnonzero(s[idx][1:]!=s[idx][:-1]),len(y)-1]
        return idx,end
    def draws(s):
        idx,end=prepare(s)
        total=[]
        for w in np.array_split(samples,30):
            wt=w[:,block[idx]]
            tp=np.cumsum(wt*y[idx],axis=1)[:,end]
            total.append((np.diff(tp,axis=1,prepend=0)*tp/np.maximum(1,np.cumsum(wt,axis=1)[:,end])).sum(1)/np.maximum(1,tp[:,-1]))
        return np.concatenate(total)
    diff=np.mean([draws(x)-draws(z) for x,z in zip(a,b)],axis=0)
    return dict(delta=float(np.mean([average_precision_score(y,x)-average_precision_score(y,z) for x,z in zip(a,b)])),
                lo=float(np.quantile(diff,.025)),hi=float(np.quantile(diff,.975)),blocks=n,n=len(y),n_pos=int(y.sum()))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--prior',type=Path,required=True)
    args=ap.parse_args();root=args.out
    cfg=json.loads((ROOT/'configs/shift.json').read_text())
    rows=[];family=[];pairs=[]
    for src in cfg['domains']+['c17packet','iot']:
        targets=cfg['domains'] if src in cfg['domains'] else ['iot']
        base=root/src
        for method in cfg['models']:
            for seed in cfg['seeds']:
                for tr in ['rank','scale'] if method=='liquid' else ['rank']:
                    p=base/f'{tr}_{method}_{seed}.json'
                    assert p.with_suffix('.pt').is_file()
                    runs=json.loads(p.read_text())['rows']
                    assert set(r['target'] for r in runs)==set(targets)
                    rows.extend(runs)
        for tar in targets:
            d=dict(np.load(base/(tar+'_split.npz')))
            y=d['y']
            cap=d['capture'];ix=d['row']//512
            block=np.unique(np.column_stack((cap,ix)),axis=0,return_inverse=True)[1]
            keys=['target_rank__both']
            if src==tar:keys.append('target_rank__model_only')
            for key in keys:
                regime,mode=key.split('__')
                a=[];b=[];c=[]
                for seed in cfg['seeds']:
                    def load(k):
                        with np.load(base/f'rank_{k}_{seed}_{tar}.npz') as ar:return ar[key]
                    a.append(load('liquid'));b.append(load('gru'));c.append(load('unit'))
                ref_models=[('gru',b),('unit',c)] if src==tar else [('gru',b)]
                for label,ref in ref_models:
                    pairs.append(dict(src=src,target=tar,regime=regime,mode=mode,against=label,**compare(y,a,ref,block)))
            oldbase=args.prior/(src+'-'+tar)
            if not (oldbase/'split.npz').exists():continue
            old=dict(np.load(oldbase/'split.npz'))
            new_key=(d['capture'].astype('int64')<<32)+d['row']
            old_key=(old['test_capture'].astype('int64')<<32)+old['test_row']
            _,i,j=np.intersect1d(new_key,old_key,return_indices=True)
            assert np.array_equal(y[i],old['test_y'][j])
            a=[];b=[]
            for seed in cfg['seeds']:
                with np.load(base/f'rank_liquid_{seed}_{tar}.npz') as z:a.append(z['target_rank__both'][i])
                with np.load(oldbase/f'persistent_{seed}.npz') as z:b.append(z['test__persistent'][j])
            pairs.append(dict(src=src,target=tar,regime='target_rank',mode='both',against='previous',**compare(y[i],a,b,np.unique(block[i],return_inverse=True)[1])))
        print(src,'paired',flush=True)
    for row in rows:
        keys={k:row[k] for k in ['src','target','kind','transform','regime','mode','seed']}
        family.extend(dict(keys,family=name,**r) for name,r in row['family'].items())
    keys=['src','target','kind','transform','regime','mode']
    metrics=['ap','auc','recall','far','empirical_recall_fpr01','n','n_pos','n_cal']
    write(root/'summary.json',aggregation(rows,keys,metrics))
    write(root/'families.json',aggregation(family,keys+['family'],metrics))
    write(root/'paired.json',pairs)
    synthetic=json.loads((root/'irregular.json').read_text())
    assert len(synthetic)==2*5*len(cfg['models'])
    known=json.loads((root/'known_attack.json').read_text())['rows']
    write(root/'synthetic_summary.json',aggregation(synthetic,['kind','test'],['ap','mean_benign_nll']))
    write(root/'known_summary.json',aggregation(known,['source','target','adaptation'],metrics))
    write(root/'known_hoic.json',aggregation([dict(r['hoic'],source=r['source'],adaptation=r['adaptation']) for r in known if r['hoic']],['source','adaptation'],metrics))
    print('COMPLETE',len(rows),len(pairs),flush=True)
if __name__=='__main__':main()

