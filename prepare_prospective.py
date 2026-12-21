"""Build completed-flow aggregates, separating labels from scoring inputs."""
import argparse, sys, re, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def pack(start,finish,features,label,seconds,total,origin):
    finite=np.isfinite(features).all(1)&(features>=0).all(1)
    take=finite&(finish>=start)&(finish>=origin)&(finish<origin+total*seconds)
    x=features[take]; t=(finish[take]-origin)//seconds; lab=label[take]
    n=np.bincount(t,minlength=total)
    def counts(w):return np.bincount(t,weights=w,minlength=total)
    one=counts(x[:,1]==0)
    packtotal=counts(x[:,0]+x[:,1]);bytetotal=counts(x[:,2]+x[:,3])
    order=np.argsort(t,kind='stable')
    duration=(finish[take]-start[take]).astype(float)[order]
    q=np.zeros((2,total))
    stop=np.r_[0,np.cumsum(n)]
    for k in np.flatnonzero(n):
        stats=np.percentile(duration[stop[k]:stop[k+1]],[25,50,75])
        q[:,k]=[stats[1],stats[2]-stats[0]]
    values=np.column_stack((np.log1p(n),np.log1p(packtotal),np.log1p(bytetotal),one/np.maximum(1,n),np.log1p(q.T))).astype('f')
    benign=np.isin(lab,['Normal','Benign','BENIGN'])
    hoic=np.char.find(lab.astype(str),'HOIC')>=0
    labels=dict(n=n,positives=counts(~benign).astype(int),hoic=counts(hoic).astype(int))
    return values,labels,dict(input_rows=len(start),retained=int(take.sum()),dropped=int((~take).sum()),active=int((n>0).sum()))

def file_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def read_c18(path,sec):
    names=['Timestamp','Tot Fwd Pkts','Tot Bwd Pkts','TotLen Fwd Pkts','TotLen Bwd Pkts','Flow Duration','Label']
    df=pd.read_csv(path,usecols=names,low_memory=False,encoding='latin1')
    stamp=pd.to_datetime(df.Timestamp,format='%d/%m/%Y %H:%M:%S',errors='coerce')
    valid=stamp.notna()&df.Label.notna()&(df.Label!='Label')
    orig=len(df)
    df=df[valid]
    stamp=stamp[valid]
    hour=(stamp.dt.hour.to_numpy()%12).astype('int64')
    start=hour*3600+stamp.dt.minute.to_numpy()*60+stamp.dt.second.to_numpy()
    x=df[names[1:5]].apply(pd.to_numeric,errors='coerce').to_numpy(dtype=float)
    duration=pd.to_numeric(df['Flow Duration'],errors='coerce').to_numpy(dtype=float)
    duration=np.where((duration>=0)&np.isfinite(duration),np.ceil(duration/1e6),-1).astype('int64')
    finish=start+duration
    values,labels,info=pack(start,finish,x,df.Label.astype(str).to_numpy(),sec,43200//sec,0)
    info.update(raw_rows=orig,invalid_timestamp_or_label=int(orig-valid.sum()),clock='12-hour folded local clock',sha256=file_hash(path))
    return values,labels,info

def read_iscx(path,sec):
    # Read only the first five fields and the right-anchored timestamp/label fields.
    # Payload columns are variable-width in this export and never used.
    tail=re.compile(rb'(2010-06-\d\dT\d\d:\d\d:\d\d),(2010-06-\d\dT\d\d:\d\d:\d\d),(Normal|Attack)\s*$')
    rows=[];hashed=set();invalid=0;duplicates=0
    with path.open('rb') as handle:
        next(handle)
        for line in handle:
            m=tail.search(line)
            if m is None:
                invalid+=1
                continue
            head=line.split(b',',5)
            try:
                x=[float(head[i]) for i in [4,3,1,2]]
            except (ValueError,IndexError):
                invalid+=1
                continue
            token=hashlib.blake2b(line.rstrip(),digest_size=16).digest()
            if token in hashed:
                duplicates+=1
                continue
            hashed.add(token)
            rows.append((m[1].decode(),m[2].decode(),x,m[3].decode()))
    start,finish,x,y=zip(*rows)
    z0=np.datetime64('2010-06-14T00:00:00','s').astype('int64')
    start=np.array(start,dtype='datetime64[s]').astype('int64')
    finish=np.array(finish,dtype='datetime64[s]').astype('int64')
    values,labels,info=pack(start,finish,np.array(x),np.array(y),sec,86400//sec,z0)
    info.update(invalid_label_or_row=invalid,exact_duplicates=duplicates,clock='ISO dates and local 24-hour flow end',
                sha256=file_hash(path),same_second=int((start==finish).sum()))
    return values,labels,info

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('D:/dataset'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--stage',choices=['source','evaluation'],required=True)
    a=parser.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((ROOT/'configs/prospective.json').read_text())
    days=cfg['train_dates']+[cfg['source_validation_date']] if a.stage=='source' else [cfg['hoic_day']]+cfg['late_days']
    info={}
    for day in days:
        path=next((a.root/'CSECICIDS2018').glob('*'+day+'*TrafficForML*.csv'))
        values,labels,info[day]=read_c18(path,cfg['bin_seconds'])
        np.save(a.out/(day+'_features.npy'),values)
        np.savez_compressed(a.out/(day+'_labels.npz'),**labels)
        print(day,info[day]['active'],flush=True)
    if a.stage=='evaluation':
        values,labels,info['iscx']=read_iscx(a.root/'iscx2012'/'TestbedMonJun14Flows1.csv',cfg['bin_seconds'])
        np.save(a.out/'iscx_features.npy',values)
        np.savez_compressed(a.out/'iscx_labels.npz',**labels)
        print('iscx',info['iscx']['active'],flush=True)
    (a.out/(a.stage+'_audit.json')).write_text(json.dumps(info,indent=2),encoding='utf8')
if __name__=='__main__':main()

