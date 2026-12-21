"""Oddwater expert-labelled episodes, with strict leave-one-station-out splits."""
import json

import numpy as np
import pandas as pd
import torch

from accumulating_liquid_data import scenario
from run_dual_evidence_liquid import concat
from run_innovation_liquid import sequence
from run_reversible_liquid import file_hash


SITES=('sandy','pioneer')
HERBERT_TARGET=('H1160116','H1160117','H1160119')
HERBERT_SOURCE=('H1160115','H1160122','H1160126','H1160133')
CHANNELS=('Level','Cond','Tur')
FAMILY=set('ABCDEFGHIJ')


def site_data(root,site):
    if site.startswith('H'):
        return herbert_data(root,site)
    path=root/f'{site}.csv'
    frame=pd.read_csv(path).drop_duplicates().reset_index(drop=True)
    times=pd.to_datetime(frame.Timestamp,format='%d/%m/%Y %H:%M')
    if not times.is_monotonic_increasing or times.duplicated().any():
        raise ValueError(f'Timestamps out of order in {site}')
    raw=frame[list(CHANNELS)].to_numpy(dtype=float)
    seen=np.isfinite(raw)
    types=np.stack([frame[f'type_{c}'].astype(str).str.upper() for c in CHANNELS],-1)
    labels=np.stack([frame[f'label_{c}'].to_numpy()==1 for c in CHANNELS],-1)
    fault=labels&seen&np.isin(types,sorted(FAMILY))
    annotated=labels&seen&np.isin(types,sorted(FAMILY|{'L'}))
    ok=seen&~labels
    signed=np.sign(raw)*np.log1p(np.abs(raw))
    clock=times.astype('int64').to_numpy()//1000000000
    dt=np.diff(clock,prepend=clock[:1])/5400.
    hour=times.dt.hour.to_numpy()+times.dt.minute.to_numpy()/60.
    day=times.dt.dayofyear.to_numpy()
    drive=np.stack((np.sin(hour*np.pi/12),np.cos(hour*np.pi/12),
                    np.sin(day*2*np.pi/365.25),np.cos(day*2*np.pi/365.25)),axis=-1)
    return dict(signed=signed,seen=seen,ok=ok,fault=fault,types=types,times=times.astype(str).tolist(),
                channels=CHANNELS,
                dt=dt,clock=clock,annotated=annotated,drive=drive,sha=file_hash(path))


def herbert_data(root,site):
    path=root/'herbert.csv'
    f=pd.read_csv(path,usecols=['wqi_id','date_time','lev','lev_type','lev_label','tur','tur_type','tur_label'])
    f=f[f.wqi_id==int(site[1:])]
    undated=int((~np.isfinite(f.date_time)).sum())
    f=f[np.isfinite(f.date_time)].sort_values('date_time')
    clock=f.date_time.astype('int64').to_numpy()
    if len(clock)==0 or not (np.diff(clock)>0).all():
        raise ValueError(f'Timestamp integrity failure {site}')
    times=pd.to_datetime(clock+36000,unit='s')  # fixed Queensland local UTC+10
    empty=np.full(len(f),np.nan)
    raw=np.stack((f.lev,empty,f.tur),1); seen=np.isfinite(raw)
    ok=np.stack((f.lev_type.eq('Good'),np.zeros(len(f),bool),f.tur_type.eq('Good')),1)&seen
    marked=np.stack((f.lev_type.eq('Bad'),np.zeros(len(f),bool),f.tur_type.eq('Bad')),1)&seen
    types=np.stack((f.lev_label.astype(str),np.full(len(f),''),f.tur_label.astype(str)),1)
    hour=times.hour.to_numpy()+times.minute.to_numpy()/60.; d=times.dayofyear.to_numpy()
    drive=np.stack((np.sin(hour*np.pi/12),np.cos(hour*np.pi/12),np.sin(d*2*np.pi/365.25),
                    np.cos(d*2*np.pi/365.25)),-1)
    return dict(signed=np.sign(raw)*np.log1p(np.abs(raw)),seen=seen,ok=ok,fault=marked,
                annotated=marked,types=types,clock=clock,dt=np.diff(clock,prepend=clock[:1])/5400.,
                drive=drive,times=times.astype(str).tolist(),channels=('Water level','unused','TSS'),
                sha=file_hash(path),undated=undated)


def normalizer(source,border):
    training=np.where(source['ok'][:border],source['signed'][:border],np.nan)
    center=np.nanmedian(training,axis=0)
    scale=np.maximum(.1,1.4826*np.nanmedian(np.abs(training-center),axis=0))
    return center,scale


def convert(raw,ix,center,scale,recovery=None):
    drive=raw['drive'][ix]
    seen=raw['seen'][ix]
    valid=raw['ok'][ix]
    y=np.where(seen,(raw['signed'][ix]-center)/scale,0.)
    dt=raw['dt'][ix].copy(); dt[:,0]=0.
    shape=y.shape[:-1]
    y=np.pad(y,((0,0),(0,0),(0,1)))
    seen=np.pad(seen,((0,0),(0,0),(0,1)))
    valid=np.pad(valid,((0,0),(0,0),(0,1)))
    if recovery is None:
        recovery=np.zeros((*shape,4),dtype=bool)
    return sequence(drive,dt,y,seen,y,valid,recovery,np.zeros_like(seen))


def clean_windows(raw,beg,end):
    starts=np.arange(beg,end-31,dtype=np.int64)
    ix=starts[:,None]+np.arange(32)[None]
    present=int(raw['seen'].any(0).sum())
    good=raw['ok'][ix].sum((1,2)) >= .92*32*present
    outside=(~raw['fault'][ix]).all((1,2))
    regular=(raw['dt'][ix][:,1:]<=2.6667).all(1)
    return ix[good&outside&regular]


def partition(raw,begin,end,center,scale,rng,count):
    legal=clean_windows(raw,begin,end)
    if not len(legal):
        raise ValueError('No clean source windows in this split')
    ix=legal[rng.integers(len(legal),size=count)]
    normal=convert(raw,ix,center,scale)
    generated=[scenario(normal,5243+i,d)[0] for i,d in enumerate((-1,3,6,12,16))]
    return concat([normal,*generated])


def make_source(root,fit_dir):
    protocol=json.loads((fit_dir/'protocol.json').read_text(encoding='utf-8'))
    if 'targets' in protocol:
        center,scale=np.asarray(protocol['center']),np.asarray(protocol['scale'])
        training=[]; validation=[]
        for i,site in enumerate(protocol['sources']):
            raw=herbert_data(root,site)
            if raw['sha']!=protocol['source_sha']:
                raise ValueError('Herbert archive conversion changed')
            cut=protocol['cuts'][site]
            if len(clean_windows(raw,0,cut)):
                training.append(partition(raw,0,cut,center,scale,np.random.default_rng(4411+i),224))
            if len(clean_windows(raw,cut+32,len(raw['seen']))):
                validation.append(partition(raw,cut+32,len(raw['seen']),center,scale,np.random.default_rng(9921+i),72))
        if not training or not validation:
            raise ValueError('Herbert needs at least one clean source training and calibration split')
        return concat(training),concat(validation),protocol
    raw=site_data(root,protocol['source'])
    if raw['sha']!=protocol['source_sha']:
        raise ValueError('Source changed after split was defined')
    cut=protocol['cut']
    center,scale=np.asarray(protocol['center']),np.asarray(protocol['scale'])
    train=partition(raw,0,cut,center,scale,np.random.default_rng(110873),448)
    val=partition(raw,cut+32,len(raw['seen']),center,scale,np.random.default_rng(776130),160)
    return train,val,protocol


def episodes(raw):
    active=raw['annotated'].any(-1)
    start=0
    events=[]
    while start<len(active):
        if not active[start]:
            start+=1
            continue
        end=start+1
        while end<len(active) and active[end] and 0.<raw['dt'][end]<=2.6667:
            end+=1
        if end-start>=3 and raw['fault'][start:end].any():
            events.append((start,end))
        start=end
    merged=[]
    for start,end in events:
        if merged:
            before,finish=merged[-1]
            overlap=raw['annotated'][before:finish].any(0)&raw['annotated'][start:end].any(0)
            short=(raw['clock'][start]-raw['clock'][finish-1])<=36*3600
            if short and overlap.any() and not (raw['ok'][finish:start]&overlap).any():
                merged[-1]=(before,end)
                continue
        merged.append((start,end))
    return merged


def target_window(raw,begin,end,next_begin,center,scale):
    start=max(0,begin-16)
    if begin-start<5 or end>=len(raw['clock']):
        return None
    limit=min(next_begin,int(np.searchsorted(raw['clock'],raw['clock'][end-1]+36*3600,side='right')))
    affected=raw['annotated'][begin:end].any(0)
    columns={}
    for j in np.flatnonzero(affected):
        points=np.flatnonzero(raw['ok'][end:limit,j])+end
        if len(points)>=4:
            columns[j]=points[1:6]
    if not columns:
        return None
    stop=max(p[-1] for p in columns.values())+1
    pos=np.arange(start,stop)[None]
    marked=np.zeros((1,len(pos[0]),4),dtype=bool)
    for channel,points in columns.items():
        marked[0,points-start,channel]=True
    x=convert(raw,pos,center,scale,marked)
    age=torch.from_numpy((pos-begin).astype(np.int32))
    d=torch.tensor([end-begin],dtype=torch.int32)
    return x,age,d


def make_target(root,fit_dir,site_override=None):
    fit=json.loads((fit_dir/'protocol.json').read_text(encoding='utf-8'))
    site=fit['target'] if site_override is None else site_override
    raw=site_data(root,site)
    scale=np.asarray(fit['scale']); center=np.asarray(fit['center'])
    record={}; facts={}; excluded=[]
    events=episodes(raw)
    for i,(b,e) in enumerate(events):
        next_begin=events[i+1][0] if i+1<len(events) else len(raw['seen'])
        example=target_window(raw,b,e,next_begin,center,scale)
        label=f'event{i+1:03d}'
        counts=raw['annotated'][b:e].sum(1)
        sync=(counts>=2)
        # Detect strictly consecutive synchronous points inside the event.
        transitions=np.diff(np.r_[False,sync,False].astype(int))
        longest=max(np.flatnonzero(transitions==-1)-np.flatnonzero(transitions==1),default=0)
        window=dict(onset=raw['times'][b],last_flag=raw['times'][e-1],duration=e-b,
                    synchrony=int(longest),raw_types=sorted(set(raw['types'][b:e][raw['annotated'][b:e]])),
                    affected=[c for c,hit in zip(raw['channels'],raw['annotated'][b:e].any(0)) if hit],
                    flagged_points=int((counts>0).sum()))
        if example is None:
            window['reason']='insufficient_clean_recovery_within_36h_before_next_fault'
            excluded.append(window)
            continue
        record[label]=example; facts[label]=window
    clean=clean_windows(raw,0,len(raw['seen']))
    keep=[]
    previous=-32
    for ix in clean:
        if ix[0]>=previous+32:
            keep.append(ix); previous=int(ix[0])
    if keep:
        x=convert(raw,np.stack(keep),center,scale)
        record['background']=(x,torch.full(x.gap.shape,-10,dtype=torch.int32),
                              torch.zeros(len(x.gap),dtype=torch.int32))
    return record,dict(target=site,source=fit.get('sources',fit['target']) if site.startswith('H') else fit['source'],
                       events=facts,excluded=excluded,sha256=raw['sha'],
                       natural_windows=len(keep),features=list(raw['channels']),window_prefix=16,
                       fault_type='expert_technical_nonmissing',seconds_per_gap_unit=5400,
                       undated_excluded=raw.get('undated',0))


def setup(real,fit_dir,target):
    if target=='herbert':
        sites={key:herbert_data(real,key) for key in HERBERT_SOURCE}
        cuts={k:int(.65*len(v['seen'])) for k,v in sites.items()}
        z=np.concatenate([np.where(v['ok'][:cuts[k]],v['signed'][:cuts[k]],np.nan) for k,v in sites.items()])
        center=np.zeros(z.shape[1]); scale=np.ones(z.shape[1])
        known=np.isfinite(z).any(0)
        center[known]=np.nanmedian(z[:,known],axis=0)
        scale[known]=np.maximum(.1,1.4826*np.nanmedian(np.abs(z[:,known]-center[known]),axis=0))
        protocol=dict(target='herbert',targets=HERBERT_TARGET,sources=HERBERT_SOURCE,cuts=cuts,
                      center=center.tolist(),scale=scale.tolist(),source_sha=next(iter(sites.values()))['sha'],
                      source_coverage={k:dict(train_windows=len(clean_windows(v,0,cuts[k])),
                                              calibration_windows=len(clean_windows(v,cuts[k]+32,len(v['seen']))),
                                              undated_excluded=v['undated']) for k,v in sites.items()})
        (fit_dir/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
        return
    source=next(s for s in SITES if s!=target)
    raw=site_data(real,source)
    cut=int(.65*len(raw['seen']))
    mu,sd=normalizer(raw,cut)
    protocol=dict(source=source,target=target,cut=cut,center=mu.tolist(),scale=sd.tolist(),source_sha=raw['sha'],
                  source_last_train=raw['times'][cut-1],source_first_val=raw['times'][cut+32])
    (fit_dir/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
