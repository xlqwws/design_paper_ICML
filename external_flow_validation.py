"""Timestamp-preserving flow validation for the locked 2018 detector."""
import argparse
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score,roc_curve
from freeze_flow_screen import sha,classifier,SEEDS
from prospective_flow_screen import score
from run_shift import FLOW,Rank
from dlvae_icml.data import FEATURE_ALIASES,normalize_name
from dlvae_icml.calibration import ConformalCalibrator

def save(path,content):
    path.write_text(json.dumps(content,indent=2,allow_nan=False),encoding='utf8')

def parse_time(values,kind):
    if kind=='portmap':
        formats=['%Y-%m-%d %H:%M:%S.%f','%Y-%m-%d %H:%M:%S']
    else:
        formats=['%d/%m/%Y %H:%M','%d/%m/%Y %H:%M:%S','%d/%m/%Y %I:%M:%S %p','%d/%m/%Y %I:%M %p']
    t=pd.Series(pd.NaT,index=values.index,dtype='datetime64[ns]')
    for fmt in formats:
        missing=t.isna()
        t.loc[missing]=pd.to_datetime(values[missing],format=fmt,errors='coerce')
    return t

def read_frame(opener, kind, capture):
    with opener() as f:
        names=list(pd.read_csv(f,nrows=0))
    cols={normalize_name(k):k for k in names}
    feature=[next(cols[a] for a in FEATURE_ALIASES[k] if a in cols) for k in FLOW]
    label,stamp,dur=[cols[n] for n in ['label','timestamp','flowduration']]
    with opener() as f:
        d=pd.read_csv(f,usecols=list(set(feature+[stamp,label,dur])),encoding='latin1',low_memory=False)
    clock=parse_time(d[stamp],kind)
    duration=pd.to_numeric(d[dur],errors='coerce')
    good=clock.notna()&duration.between(0,3.6e9)&d[label].notna()
    t=clock[good].astype('int64').to_numpy()//1000
    finish=t+duration[good].round().astype('int64').to_numpy()
    v=d.loc[good,feature].apply(pd.to_numeric,errors='coerce').to_numpy(dtype='f')
    v[~np.isfinite(v)]=np.nan
    cats=d.loc[good,label].astype(str).str.strip().to_numpy(dtype=str)
    bins=finish//10000000
    unique,ids,count=np.unique(bins,return_inverse=True,return_counts=True)
    prev=[np.searchsorted(unique,bins-h)-0 for h in [1,3,8]]
    prefix=np.r_[0,np.cumsum(count)]
    k=np.searchsorted(unique,bins)
    history=np.column_stack([np.log1p((prefix[k]-prefix[i])/h) for i,h in zip(prev,[1,3,8])]).astype('f')
    info=dict(records=len(d),valid=len(v),invalid_time=int(clock.isna().sum()),
              minute_precision=int(((t//1000000)%60==0).sum()),start=str(clock[good].min()),
              end=str(pd.to_datetime(finish.max(),unit='us')),capture=capture)
    return dict(x=v,label=cats,time=finish,bin=bins,current=np.log1p(count[ids]).astype('f'),
                history=history,capture=np.full(len(v),capture),row=np.flatnonzero(good)),info

def prepare(paths,folder):
    folder.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(paths/'insdn.zip') as z:
        part=[]
        for idx,p in enumerate(sorted(x for x in z.namelist() if x.lower().endswith('.csv'))):
            d,info=read_frame(lambda:z.open(p),'insdn',idx)
            part.append((d,dict(info,file=p)))
    d,info=read_frame(lambda:(paths/'portmap.csv').open('rb'),'portmap',0)
    targets=[('portmap',[(d,dict(info,file='portmap.csv'))]),('insdn',part)]
    if (paths/'udplag.csv').exists():
        u,meta=read_frame(lambda:(paths/'udplag.csv').open('rb'),'portmap',0)
        targets.append(('udplag',[(u,dict(meta,file='udplag.csv'))]))
    for tag,groups in targets:
        a={k:np.concatenate([f[k] for f,_ in groups]) for k in groups[0][0]}
        # The earlier fifth of time range supplies the commissioning opportunity.
        # For the independent site the normal capture establishes the calendar boundary.
        benign=np.isin(np.char.lower(a['label']),['benign','normal'])
        x=a['time'][benign] if tag=='insdn' else a['time']
        cut=(int(x.min())+int((x.max()-x.min())*.20))//10000000*10000000
        a.update(cut=np.array(cut),earlier=a['time']<cut,benign=benign,
                 ddos=np.isin(np.char.lower(a['label']),['ddos','portmap','udp-lag','udplag']))
        np.savez_compressed(folder/(tag+'.npz'),**a)
        save(folder/(tag+'_audit.json'),dict(files=[i for _,i in groups],timestamp_cut_label=str(pd.to_datetime(cut,unit='us')),
            archive_sha256=sha(paths/('insdn.zip' if tag=='insdn' else tag+'.csv')),
            benign_earlier=int((benign&a['earlier']).sum()),benign_later=int((benign&~a['earlier']).sum()),
            ddos_earlier=int((a['ddos']&a['earlier']).sum()),ddos_later=int((a['ddos']&~a['earlier']).sum())))
        print(tag,len(a['label']),int((a['ddos']&~a['earlier']).sum()),flush=True)

def assess(score,attack,pred,blocks):
    n=len(attack)
    positives=int(attack.sum())
    benign=n-positives
    fp=int((pred&~attack).sum())
    tp=int((pred&attack).sum())
    f,t,_=roc_curve(attack,score,drop_intermediate=False)
    far=fp/benign
    recall=tp/positives
    _,block=np.unique(blocks,return_inverse=True,axis=0)
    size=int(block.max())+1
    rng=np.random.default_rng(420)
    weights=rng.multinomial(size,np.full(size,1/size),size=500)
    def ci(q,w):
        top=weights@np.bincount(block,weights=w,minlength=size)
        bot=weights@np.bincount(block,weights=q,minlength=size)
        return np.quantile(top[bot>0]/bot[bot>0],[.025,.975]).tolist()
    return dict(n=n,benign=benign,attacks=positives,fp=fp,tp=tp,far=far,recall=recall,
        recall_at_budget=recall if far<=.01 else None,empirical_roc_at_fpr1=float(t[f<=.01].max()),
        average_precision=float(average_precision_score(attack,score)),far_ci=ci(~attack,pred&~attack),
        recall_ci=ci(attack,pred&attack),blocks=size,unique_scores=int(np.unique(score).size))

def load_locked(root):
    f=json.loads((root/'freeze.json').read_text())
    assert all(sha(root/k)==v for k,v in f['archive'].items())
    a=dict(np.load(root/'normalization.npz',allow_pickle=False))
    rank=Rank(False,torch.tensor(a['rank_anchor'],device='cuda'))
    models=[]
    for seed in SEEDS:
        m=classifier('cuda')
        m.load_state_dict(torch.load(root/f'known_c18_{seed}.pt',map_location='cuda',weights_only=True))
        models.append(m.eval())
    return f,a,rank,models

def frozen(data,lock,out):
    f,a,rank,models=load_locked(lock)
    results=[]
    for tag in ['portmap','insdn','udplag']:
        if not (data/(tag+'.npz')).exists():continue
        d=dict(np.load(data/(tag+'.npz'),allow_pickle=False))
        cutoff=d['earlier']
        calibration=d['benign']&cutoff
        test=(~cutoff)&(d['benign']|d['ddos'])
        logit=score(models,rank,d['x'])
        s=(logit-a['median'][0])/a['scale'][0]+(d['current']-a['median'][1])/a['scale'][1]
        # Labels after the cutoff are used only to compute metrics.
        policies={'source_lock':f['threshold'],'local_past':ConformalCalibrator(f['alpha']).fit(s[calibration]).threshold_ if calibration.any() else float('inf')}
        for name,t in policies.items():
            pred=s[test]>t
            met=assess(s[test],d['ddos'][test],pred,np.column_stack((d['capture'][test],d['bin'][test]//30)))
            results.append(dict(dataset=tag,policy=name,threshold=float(t) if np.isfinite(t) else None,n_cal=int(calibration.sum()) if name=='local_past' else f['n_cal'],**met))
        np.savez_compressed(out/(tag+'_frozen_ledger.npz'),score=s,earlier=cutoff,test=test,**{
            name:s>t for name,t in policies.items()})
        print(tag,results[-2]['far'],results[-2]['recall'],results[-1]['far'],results[-1]['recall'],flush=True)
    save(out/'frozen_results.json',results)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True);p.add_argument('--lock',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    assert (a.lock/'freeze.json').exists()
    prep=a.out/'prepared'
    prepare(a.input,prep)
    frozen(prep,a.lock,a.out)
if __name__=='__main__':main()

