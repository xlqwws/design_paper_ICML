"""Rebuild tables from scores. No missing runs, row-level resampling or test tuning."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,roc_curve
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from dlvae_icml.calibration import ConformalCalibrator
from dlvae_icml.statistics import paired_sign_flip_test,holm_adjust

def write(file,data):
    file.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')

def metrics(y,s,p):
    pos=y.astype(bool)
    assert np.isfinite(s).all() and pos.any() and (~pos).any()
    f,t,_=roc_curve(y,s)
    return dict(n=len(y),attacks=int(pos.sum()),ap=float(average_precision_score(y,s)),auc=float(roc_auc_score(y,s)),
                far=float(p[~pos].mean()),recall=float(p[pos].mean()),fpr95=float(f[t>=.95][0]),
                precision=float(p[pos].sum()/max(1,p.sum())),fp=int(p[~pos].sum()),tp=int(p[pos].sum()))

def summarized(rows,keys,measures):
    groups={}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys),[]).append(row)
    results=[]
    for idx,items in groups.items():
        line=dict(zip(keys,idx));line['runs']=len(items)
        for k in measures:
            a=[r[k] for r in items]
            line[k]=float(np.mean(a));line[k+'_sd']=float(np.std(a,ddof=1)) if len(a)>1 else None
        results.append(line)
    return results

def block_indices(cap):
    # Nonoverlapping blocks of 64 sampled windows within each capture.
    g=np.empty(len(cap),int);start=0
    for v in np.unique(cap):
        ix=np.flatnonzero(cap==v)
        g[ix]=start+np.arange(len(ix))//64
        start=g[ix].max()+1
    return g

def uncertainty(y,cap,cache,name):
    g=block_indices(cap)
    n=g.max()+1
    rng=np.random.default_rng(1127)
    weights=rng.multinomial(n,np.full(n,1/n),size=1000)
    ci={};tests=[]
    base=cache['liquid']
    def sums(a,mask):
        return np.bincount(g[mask],weights=a[mask],minlength=n)
    def interval(a,mask):
        numerator=sums(a,mask);den=sums(np.ones(len(y)),mask)
        draws=weights@den;ok=draws>0
        bound=np.quantile((weights[ok]@numerator)/draws[ok],[.025,.975])
        return dict(mean=float(a[mask].mean()),lo=float(bound[0]),hi=float(bound[1]),blocks=int((den>0).sum()))
    # Keep finite event- and benign-count denominators separate. Average over seeds before inference.
    def avg(k,metric):return np.mean([item[metric] for item in cache[k]],axis=0)
    for metric,mask in [('far',y==0),('recall',y==1),('repeat_change',y>=0),('repeat_flip',y>=0),
                        ('repeat_lost',y==1),('swap_change',y>=0)]:
        field='pred' if metric in ('far','recall') else metric
        a=avg('liquid',field)
        ci[metric]=interval(a,mask)
        refs=['uncapped','null','gru','aced','legacy','tranad','usad','iforest','knn'] if field=='pred' else ['uncapped','average']
        for ref in refs:
            delta=a-avg(ref,field)
            stats=interval(delta,mask)
            # Sign flip of block totals targets the window-weighted difference.
            u=sums(delta,mask)
            z=paired_sign_flip_test(u,np.zeros(len(u)),repeats=10000,seed=2027)
            tests.append(dict(task=name,metric=metric,against=ref,p=z['p_value_two_sided'],**stats))
    # Weighted bootstrap of exact tied AP and AUROC, preserving seed pairing.
    for metric in ('ap','auc'):
        ci[metric]={}
    def rank_draws(score):
        order=np.argsort(-score,kind='stable')
        stop=np.r_[np.flatnonzero(np.diff(score[order])),len(y)-1]
        labels=y[order]
        ap=[];auc=[]
        for batch in np.array_split(weights[:500],25):
            w=batch[:,g[order]].astype(float)
            tp=np.cumsum(w*labels,axis=1)[:,stop]
            count=np.cumsum(w,axis=1)[:,stop]
            fp=count-tp
            dt=np.diff(tp,axis=1,prepend=0)
            ap.append((dt*tp/np.maximum(count,1)).sum(1)/np.maximum(tp[:,-1],1))
            auc.append(1-(dt*(fp-.5*np.diff(fp,axis=1,prepend=0))).sum(1)/np.maximum(tp[:,-1]*fp[:,-1],1))
        return np.array([np.concatenate(ap),np.concatenate(auc)])
    for k in ['liquid','uncapped','null','gru','aced','tranad','knn','persistent','legacy','persistent_no_liquid','knn_pool_only']:
        draws=np.mean([rank_draws(a['score']) for a in cache[k]],axis=0)
        if k=='liquid':main=draws
        if k=='persistent':follow=draws
        for j,metric in enumerate(('ap','auc')):
            lo,hi=np.quantile(draws[j],[.025,.975])
            dl,dh=np.quantile(main[j]-draws[j],[.025,.975])
            ci[metric][k]=dict(lo=float(lo),hi=float(hi),delta_lo=float(dl),delta_hi=float(dh))
            if k in ('legacy','persistent_no_liquid','knn_pool_only'):
                dl,dh=np.quantile(follow[j]-draws[j],[.025,.975])
                ci[metric][k].update(persistent_delta_lo=float(dl),persistent_delta_hi=float(dh))
    for metric,mask in [('far',y==0),('recall',y==1)]:
        a=avg('persistent','pred')
        ci['persistent_'+metric]=interval(a,mask)
        for ref in ['legacy','persistent_no_liquid','knn_pool_only','tranad','knn']:
            delta=a-avg(ref,'pred')
            u=sums(delta,mask)
            z=paired_sign_flip_test(u,np.zeros(len(u)),repeats=10000,seed=2027)
            tests.append(dict(task=name,metric='persistent_'+metric,against=ref,p=z['p_value_two_sided'],**interval(delta,mask)))
    return ci,tests

def analyze(root,task,cfg):
    folder=root/task
    source,target=task.split('-')
    within=source==target
    with np.load(folder/'split.npz') as d: data=dict(d)
    y=data['test_y'];family=data['test_family']
    attack_names=np.unique(family[y==1])
    masks={k:family==k for k in attack_names}
    rows=[];stress=[];sensitivity=[];families=[];cache={};cost=[]
    for kind in cfg['models']+cfg['classical']+['tranad','usad','persistent']:
        seeds=cfg['seeds'] if kind not in cfg['classical'] or kind=='iforest' else cfg['seeds'][:1]
        for seed in seeds:
            name=kind+'_'+str(seed)
            if kind!='persistent': log=json.loads((root/source/(name+'.json')).read_text())
            if kind not in cfg['classical'] and kind!='persistent':
                assert (root/source/(name+'.pt')).is_file()
                cost.append(dict(source=source,model=kind,seed=seed,**{k:v for k,v in log.items() if k not in ['val','loss_val']}))
            with np.load(folder/(name+'.npz')) as z: arr=dict(z)
            methods=[k[6:] for k in arr if k.startswith('test__')]
            expected={'liquid','uncapped','null','average','cap005','cap100'} if kind=='liquid' else ({'aced','aced_no_prior'} if kind=='aced' else {kind})
            if kind=='persistent':
                methods.remove('anchor_check')
                expected=set(json.loads((root/'followup.json').read_text())['config']['models'])
                assert np.all(arr['test__persistent']>=arr['test__anchor_check'])
            assert set(methods)==expected
            for k in methods:
                s=arr['test__'+k]
                assert len(s)==len(y)
                if k=='liquid':
                    assert np.max(np.abs(s-arr['test__null']))<cfg['budget']+1e-5
                base=dict(task=task,model=k,seed=seed)
                for cal in (['cal'] if within else ['src_cal','cal']):
                    c=arr[cal+'__'+k]
                    assert len(c)==len(data[cal+'_y'])
                    cc=ConformalCalibrator(cfg['alpha']).fit(c)
                    p=cc.predict(s)
                    assert (p==(cc.p_values(s)<=cfg['alpha'])).all()
                    fam_rec=[]
                    for fam,mask in masks.items():
                        r=float(p[mask].mean())
                        if mask.sum()>=20: fam_rec.append(r)
                        if within or k=='liquid':
                            families.append(dict(**base,cal=cal,family=str(fam),n=int(mask.sum()),recall=r))
                    rows.append(dict(**base,cal=cal,n_cal=len(c),threshold=cc.threshold_,macro20=float(np.mean(fam_rec)),**metrics(y,s,p)))
                if not within:continue
                rec=dict(score=s,pred=p)
                if k in ('liquid','uncapped','average','null','gru','aced','legacy','persistent','persistent_no_liquid','persistent_no_history_pool'):
                    for key in (cfg['stress'] if kind!='persistent' else ['repeat','swap','reverse','missing30','missing70','noise']):
                        q=arr[key+'__'+k]
                        pp=cc.predict(q);diff=np.abs(q-s)
                        if key in ('repeat','swap','reverse') and k=='liquid':
                            assert diff.max()<=2*cfg['budget']+1e-5
                            assert ((np.abs(arr['test__null']-cc.threshold_)<=cfg['budget']+1e-5)|(p==pp)).all()
                        stress.append(dict(**base,stress=key,change=float(diff.mean()),max_change=float(diff.max()),
                          flip=float((pp!=p).mean()),lost=float(((p==1)&(pp==0))[y==1].mean()),**metrics(y,q,pp)))
                        if key in ('repeat','swap'):
                            rec[key+'_change']=diff;rec[key+'_flip']=pp!=p;rec[key+'_lost']=(p==1)&(pp==0)
                cache.setdefault(k,[]).append(rec)
                if k in ('liquid','uncapped','null','aced','gru','iforest','knn','tranad','usad','legacy','persistent','persistent_no_liquid','knn_pool_only'):
                    for scope in ('fresh','all_fresh','benign_history','attack_history'):
                        mask=data['test_'+scope] if 'fresh' in scope else ((data['test_history_attack']==0)==(scope=='benign_history'))
                        if np.unique(y[mask]).size==2:
                            sensitivity.append(dict(**base,scope=scope,**metrics(y[mask],s[mask],p[mask])))
                    for n in cfg['calibration_sizes']:
                        if n<=len(c):
                            small=ConformalCalibrator(cfg['alpha']).fit(c[:n])
                            pred=small.predict(s)
                            sensitivity.append(dict(**base,scope='cal_'+str(n),far=float(pred[y==0].mean()),recall=float(pred[y==1].mean()),n=len(y)))
    ci,tests=uncertainty(y,data['test_capture'],cache,task) if within else ({},[])
    return dict(rows=rows,stress=stress,sensitivity=sensitivity,families=families,ci=ci,tests=tests,cost=cost)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--tasks',nargs='*')
    args=parser.parse_args();root=args.out
    cfg=json.loads((root/'run_deep.json').read_text())['config']
    tasks=[s+'-'+t for s,targets in cfg['sources'].items() for t in targets]
    dest=root/'tables';dest.mkdir(exist_ok=True)
    for task in (args.tasks or tasks):
        results=analyze(root,task,cfg)
        write(dest/(task+'.json'),results)
        print(task,len(results['rows']),flush=True)
    if args.tasks: return
    allresults=[json.loads((dest/(k+'.json')).read_text()) for k in tasks]
    tests=[a for r in allresults for a in r['tests']]
    for a,v in zip(tests,holm_adjust([a['p'] for a in tests])):a['holm']=v
    write(dest/'paired.json',tests)
    measures=['ap','auc','far','recall','fpr95','precision']
    for table,keys,m in [('rows',['task','model','cal'],measures+['macro20','n','attacks','n_cal']),
                         ('stress',['task','model','stress'],measures+['change','max_change','flip','lost']),
                         ('families',['task','model','cal','family'],['n','recall']),
                         ('sensitivity',['task','model','scope'],['n','far','recall'])]:
        rows=[a for r in allresults for a in r[table]]
        write(dest/(table+'_summary.json'),summarized(rows,keys,m))
    print('ALL_TASKS_COMPLETE',flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=2):main()

