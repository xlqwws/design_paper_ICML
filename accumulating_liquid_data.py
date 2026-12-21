"""Matched persistent changes and faults with a controlled indistinguishable prefix."""
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from reversible_liquid_data import Beijing, POLLUTANTS, concat, file_hash, sequence, synthetic


TRAIN = 801323
VALIDATION = 1189243
TEST = 2561899
LENGTHS = (3,5,8,12,16)
SELECTED_CITIES = ('Delhi','Mumbai','Bengaluru','Hyderabad','Kolkata')


def scenario(base, seed, duration, sparse=False):
    """duration=-1 is a persistent change, duration=0 denotes the no-event control."""
    rng = np.random.default_rng(seed)
    y0 = base.target.numpy()
    gap = base.gap.numpy()
    if sparse:
        gap = rng.choice([1.,1.,2.,4.,8.],size=gap.shape)
        gap[:,0]=0.
    n,t,c = y0.shape
    begin = rng.integers(6,11,(n,1))
    age = np.arange(t)[None] - begin
    amplitude = rng.uniform(.60,3.25,(n,1,1))*rng.uniform(.82,1.18,(n,1,c))
    direction = rng.choice([-1.,1.],size=(n,1,c))
    direction = np.where(rng.random((n,1,1))<.5,direction[:,:,:1],direction)
    offset = amplitude*direction
    enabled = age>=0
    pulse = enabled & (age<max(0,duration))
    y = y0 + (enabled[...,None]*offset if duration<0 else 0.)
    raw = y + pulse[...,None]*offset + rng.normal(0.,.10,y.shape)
    # Background anomalies are paired as well. Exclude the onset to keep the
    # controlled perturbation exactly equal in the two worlds at its first step.
    noise = (rng.random(y.shape)<.033) & (age[...,None]!=0)
    raw += noise*rng.uniform(-5.0,5.0,y.shape)
    valid = base.valid.numpy()
    available = valid & (rng.random(y.shape)<(.62 if sparse else .90))
    if duration<0:
        early = (age>=1)&(age<=5)
    elif duration>0:
        early = (age>duration)&(age<=duration+5)
    else:
        early = np.zeros_like(age,dtype=bool)
    return sequence(base.drive.numpy(),gap,np.where(available,raw,0.),available,y,valid,
                    np.broadcast_to(early[...,None],y.shape),
                    pulse[...,None]&available),torch.from_numpy(age.astype(np.int32))


def paired(base,seed,sparse=False):
    names = [('jump',-1),*[('fault'+str(k),k) for k in LENGTHS],('stationary',0)]
    result = {name:scenario(base,seed,d,sparse) for name,d in names}
    change,age = result['jump']
    for k in LENGTHS:
        fault,_ = result['fault'+str(k)]
        shared = age<k
        # Different float addition order is unnecessary in either world; allow
        # only numerical roundoff from the NumPy intermediate type.
        torch.testing.assert_close(change.obs[shared],fault.obs[shared],rtol=0.,atol=1.e-6)
        assert torch.equal(change.visible,fault.visible)
    return result


def source_data(dataset,beijing):
    if dataset=='synthetic':
        t = synthetic(1680,TRAIN,'stationary')
        v = synthetic(320,VALIDATION,'stationary')
        durations = (-1,0,1,3,6,10)
        train = concat([scenario(t,TRAIN+1,d,sparse=d==6)[0] for d in durations])
        val = concat([scenario(v,VALIDATION+1,d)[0] for d in (-1,0,3,5,8,12)])
        return train,val,dict(train_seed=TRAIN,validation_seed=VALIDATION,durations=durations)
    b = Beijing(beijing)
    rng = np.random.default_rng(TRAIN)
    from run_dual_evidence_liquid import HOLDOUT
    sites = [k for k in b.tables if k not in HOLDOUT]
    raw = [b.series(rng,k,'train',256,False) for k in sites]
    validation = [b.series(rng,k,'val',64,False) for k in sites]
    train = concat([*raw,*[scenario(s,TRAIN+i,d,sparse=d==6)[0]
                          for i,s in enumerate(raw) for d in (-1,1,3,6,10)]])
    val = concat([*validation,*[scenario(s,VALIDATION+i,d)[0]
                               for i,s in enumerate(validation) for d in (-1,3,5,8,12)]])
    return train,val,dict(sites=sites,years=[2013,2015],validation_year=2016,sha=file_hash(beijing))


def external(india,beijing,start='2019-10-01',stop='2020-01-01',period='2019-Q4'):
    b = Beijing(beijing)
    grid = pd.date_range(start,pd.Timestamp(stop)-pd.Timedelta(hours=1),freq='h')
    columns = ['StationId','Datetime',*POLLUTANTS]
    with ZipFile(india) as z:
        with z.open('stations.csv') as f:
            stations = pd.read_csv(f).drop_duplicates('StationId').set_index('StationId')
        keep = stations[stations.City.isin(SELECTED_CITIES)].index
        with z.open('station_hour.csv') as f:
            pieces=[]
            for frame in pd.read_csv(f,usecols=columns,chunksize=250000):
                mask=frame.Datetime.ge(start)&frame.Datetime.lt(stop)&frame.StationId.isin(keep)
                pieces.append(frame.loc[mask])
    raw = pd.concat(pieces,ignore_index=True)
    raw['Datetime']=pd.to_datetime(raw['Datetime'],errors='raise')
    index = raw.groupby(['StationId','Datetime'])[list(POLLUTANTS)].mean()
    hours,days = grid.hour.to_numpy(),grid.dayofyear.to_numpy()
    drive0=np.stack((np.sin(hours*np.pi/12),np.cos(hours*np.pi/12),
                     np.sin(days*2*np.pi/365.25),np.cos(days*2*np.pi/365.25)),-1)
    output,meta={},{}
    for city in SELECTED_CITIES:
        accepted=0
        for tag in sorted(stations[stations.City==city].index):
            if tag not in raw.StationId.values:
                continue
            values=index.loc[tag].reindex(grid).to_numpy(copy=True)
            valid=np.isfinite(values)&(values>=0.)
            coverage=valid.mean(0)
            if np.min(coverage)<.60:
                continue
            values[:,3] *= 1000.  # CPCB CO mg/m3 -> Beijing micrograms/m3
            y=np.where(valid,(np.log1p(np.maximum(values,0.))-b.center)/b.scale,0.)
            n=len(y)//32
            y, v = y[:n*32].reshape(n,32,4),valid[:n*32].reshape(n,32,4)
            drive=drive0[:n*32].reshape(n,32,4)
            gap=np.ones((n,32)); gap[:,0]=0.
            empty=np.zeros_like(v)
            output[tag]=sequence(drive,gap,y,v,y,v,empty,np.zeros_like(v))
            meta[tag]=dict(city=city,name=stations.loc[tag,'StationName'],coverage=coverage.tolist(),episodes=n)
            accepted+=1
            if accepted==3:
                break
    if len(output)<8 or len({v['city'] for v in meta.values()})<3:
        raise ValueError(f'External manifest insufficient {meta}')
    return output,dict(period=period,sha=file_hash(india),stations=meta,channels=POLLUTANTS)


def tests(dataset,india,beijing):
    if dataset=='synthetic':
        base=synthetic(1024,TEST,'stationary')
        samples=paired(base,TEST+1)
        sparse=paired(base,TEST+2,True)
        samples.update({'sparse_'+k:v for k,v in sparse.items() if k in ('jump','fault8','fault12')})
        return samples,dict(seed=TEST,episodes=1024,bursts=LENGTHS)
    stations,metadata=external(india,beijing)
    record={}
    for i,(k,v) in enumerate(stations.items()):
        record[k+'_natural']=(v,torch.full(v.gap.shape,-10,dtype=torch.int32))
        record.update({k+'_'+c:s for c,s in paired(v,TEST+20+i).items() if c!='stationary'})
    return record,metadata
