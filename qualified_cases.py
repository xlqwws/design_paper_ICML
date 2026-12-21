"""Prospective physical testbed replay and a fresh matched synthetic holdout."""
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from accumulating_liquid_data import paired, synthetic
from run_innovation_liquid import sequence
from run_reversible_liquid import file_hash


SEED = 7791203
HOLDOUT_SEED = 7109431
CHANNELS = ('Pressure', 'Volume Flow RateRMS', 'Accelerometer1RMS', 'Accelerometer2RMS')
SKAB_SHA = '5afa5de6cdb053084231f4bef896f921ed181d565af0c01dbe36bfe64191526c'


def synthetic_holdout():
    base = synthetic(512, HOLDOUT_SEED, 'stationary')
    samples = paired(base, HOLDOUT_SEED + 1)
    data = {}
    for k, (seq, age) in samples.items():
        d = -1 if k == 'jump' else int(k[5:]) if k.startswith('fault') else 0
        data[k] = seq, age, torch.full((len(age),), d, dtype=torch.int32)
    rng = np.random.default_rng(HOLDOUT_SEED + 2)
    clean = base.target.numpy()
    t = np.arange(clean.shape[1])[None, :, None]
    direction = rng.choice((-1., 1.), size=(len(clean), 1, clean.shape[2]))
    for kind in ('ramp', 'volatility', 'partial_return'):
        onset, end = 8, 24
        u = np.clip((t-onset+1)/14., 0., 1.)
        error = (1.8*u + .18*rng.standard_normal(clean.shape))*direction
        actual = clean.copy()
        if kind == 'volatility':
            error = 1.60 * rng.standard_normal(clean.shape)
        elif kind == 'partial_return':
            error = 2.2 * direction + .24 * rng.standard_normal(clean.shape)
            actual += .95 * direction * (t>=end)
        active = (t>=onset)&(t<end)
        y = actual+active*error+.07*rng.standard_normal(clean.shape)
        visible = base.visible.numpy()
        age = torch.from_numpy(np.broadcast_to((t[:,:,0]-onset),y.shape[:2]).copy().astype(np.int32))
        duration = torch.full((len(clean),),end-onset,dtype=torch.int32)
        score = (t>end)&(t<=end+5)&base.valid.numpy()
        seq = sequence(base.drive.numpy(),base.gap.numpy(),np.where(visible,y,0.),visible,actual,
                       base.valid.numpy(),score,active&visible)
        data[kind] = seq,age,duration
    return data, dict(seed=HOLDOUT_SEED, paired=True, series_per_condition=len(base.gap))


def skab_holdout(path: Path):
    if file_hash(path) != SKAB_SHA:
        raise ValueError('SKAB archive differs from the frozen source')
    data, events, exclusions = {}, {}, {}
    with ZipFile(path) as z:
        names = sorted(n for n in z.namelist() if '/data/' in n and n.endswith('.csv') and '/anomaly-free/' not in n)
        for name in names:
            group, filename = name.split('/data/')[1].split('/')
            key = group+'_'+Path(filename).stem
            frame = pd.read_csv(z.open(name), sep=';')
            timestamps = pd.to_datetime(frame.datetime, errors='raise')
            clock = timestamps.astype('int64').to_numpy()/1.e9
            label = frame.anomaly.to_numpy(dtype=int)
            if not np.isin(label,(0,1)).all() or not np.all(np.diff(clock)>0):
                raise ValueError(f'Unusable SKAB recording {name}')
            edges = np.diff(np.r_[0,label,0])
            (begin,), (end,) = np.where(edges==1)[0],np.where(edges==-1)[0]
            raw = frame[list(CHANNELS)].to_numpy(dtype=float)
            meta = dict(file=name,group=group,onset=str(timestamps.iloc[begin]),
                        last_fault=str(timestamps.iloc[end-1]),duration=int(end-begin),
                        available_return=int(len(raw)-end))
            if begin<96 or end+6>len(raw) or not np.isfinite(raw[end:end+6]).all():
                exclusions[key] = dict(meta,reason='missing clean calibration or post-fault period')
                continue
            if (np.diff(clock[end-1:end+6])>3.01).any():
                exclusions[key] = dict(meta,reason='post-fault timestamp gap')
                continue
            # The same first 96 physical readings are available to every method.
            # A fixed warmup is defined in record order and does not inspect labels.
            if not np.isfinite(raw[:96]).all():
                raise ValueError(f'Missing initial prefix in {name}')
            center = np.median(raw[:96],axis=0)
            mad = 1.4826*np.median(np.abs(raw[:96]-center),axis=0)
            norm = np.maximum(mad,np.maximum(.01*np.abs(center),1.e-5))
            scaled = (raw-center)/norm
            # This label-side diagnostic distinguishes system-level annotation
            # from corroborated multichannel response. It never enters forecasts.
            clean = scaled[begin-80:begin]
            reference = np.nanmedian(clean,axis=0)
            width = np.maximum(.35,1.4826*np.nanmedian(np.abs(clean-reference),axis=0))
            active = (np.abs(scaled[begin:end]-reference) > 3.*width).sum(-1)>=2
            moves = np.diff(np.r_[False,active,False].astype(int))
            synchronous = max(np.where(moves==-1)[0]-np.where(moves==1)[0],default=0)
            meta['multichannel_departure_run'] = int(synchronous)
            meta['nominal_return_start'] = str(timestamps.iloc[end])
            meta['prefix_clean_label_audit'] = bool(not label[:96].any())
            start = 96
            end_eval = end+6
            raw_read = scaled[start:end_eval]
            seen = np.isfinite(raw_read)
            read = np.where(seen,raw_read,0.)
            gap = np.diff(clock[start:end_eval],prepend=clock[start])
            age = np.arange(start,end_eval)-begin
            recovery = np.broadcast_to((age>end-begin)[:,None],seen.shape)&seen
            # SKAB has neither a stable calendar cycle nor source-like exogenous
            # measurements. All frozen hosts receive the same zero drive.
            sample = sequence(np.zeros((1,len(age),4)),gap[None],read[None],seen[None],read[None],
                              seen[None],recovery[None],np.zeros_like(seen)[None])
            data[key]=(sample,torch.from_numpy(age.astype(np.int32))[None],torch.tensor([end-begin],dtype=torch.int32))
            events[key]=meta
    return data, dict(station='Skoltech water-circulation testbed',sha256=SKAB_SHA,events=events,
                      excluded=exclusions,features=list(CHANNELS),seconds_per_gap_unit=1,
                      labels='author physical system onset/end; multichannel response independently audited')
