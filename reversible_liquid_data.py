"""Frozen streams and matched shift/measurement-fault counterfactuals."""
from hashlib import sha256
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from run_dual_evidence_liquid import Beijing, HOLDOUT, POLLUTANTS, concat
from run_innovation_liquid import CHANNELS, LENGTH, sequence


TRAIN_SPLIT = 369152
VAL_SPLIT = 610781
TEST_SPLIT = 947633
SYNTH_CASES = ('jump', 'pulse', 'burst', 'sparse_jump', 'sparse_pulse', 'local_jump', 'stationary')
REAL_VIEWS = ('natural', 'jump', 'pulse', 'burst')
SEEDS = (11, 22, 33)


def file_hash(path):
    with open(path, 'rb') as f:
        return sha256(f.read()).hexdigest()


def markers(age, starts):
    return (age >= 1) & (age <= 5) & starts


def apply_event(drive, gap, base, valid, rng, case, amp=(.65, 3.5), keep=.90):
    n, t, c = base.shape
    event = rng.integers(8, 17, (n, 1, 1))
    age = np.arange(t)[None, :, None] - event
    gain = rng.uniform(*amp, (n, 1, 1)) * rng.uniform(.72, 1.28, (n, 1, c))
    direction = rng.choice([-1., 1.], size=(n, 1, c))
    consistent_sign = rng.random((n, 1, 1)) < .45
    direction = np.where(consistent_sign, direction[:, :, :1], direction)
    selected = np.ones((n, 1, c), dtype=bool)
    if case == 'local_jump':
        selected = np.arange(c)[None, None] == rng.integers(c, size=(n, 1, 1))
    if case == 'stationary':
        selected.fill(False)
    shift = markers(age, selected)
    effect = gain * direction * selected
    length = {'pulse': 1, 'sparse_pulse': 1, 'burst': 3}.get(case, 0)
    persistence = case in ('jump', 'sparse_jump', 'local_jump')
    target = base + (effect * (age >= 0) if persistence else 0.)
    pulse = (age >= 0) & (age < length) & selected
    corrupted = (rng.random(base.shape) < .048) & ~(age == 0)
    impulse = rng.choice([-1., 1.], base.shape) * rng.uniform(1.25, 5.5, base.shape)
    visible = valid & (rng.random(base.shape) < keep)
    obs = target + pulse * effect + rng.normal(0., .14, base.shape) + corrupted * impulse
    return sequence(drive, gap, np.where(visible, obs, 0.), visible, target, valid, shift, pulse & visible)


def synthetic(n, seed, case):
    rng = np.random.default_rng(seed)
    sparse = case.startswith('sparse')
    gap = rng.choice([1, 1, 2, 4, 8] if sparse else [1, 1, 1, 1, 2, 3], size=(n, LENGTH))
    gap[:, 0] = 0
    time = gap.cumsum(axis=1)
    phase = rng.uniform(-np.pi, np.pi, (n, 1))
    drive = np.stack((np.sin(time / 4.7 + phase), np.cos(time / 10.1 + phase),
                      np.sin(time / 16.7 - phase), rng.normal(size=time.shape)), axis=-1)
    mix = np.array([[.8,-.35,.55,.18],[.32,.6,-.39,.4],[-.32,.28,.38,-.5],[.13,-.22,.38,.3]])
    smooth = rng.normal(0, .12, (n, LENGTH, CHANNELS))
    for t in range(1, LENGTH):
        smooth[:, t] += .76 * smooth[:, t-1]
    center = rng.normal(0, .25, (n, 1, CHANNELS))
    base = drive @ mix + .19 * drive[:, :, :1] * drive[:, :, 1:2] + smooth + center
    return apply_event(drive, gap, base, np.ones_like(base, dtype=bool), rng, case,
                       keep=.57 if sparse else .88)


def paired_synthetic(n, seed, cases):
    items = {k: synthetic(n, seed, k) for k in cases}
    for first, second in (('jump','pulse'), ('sparse_jump','sparse_pulse')):
        if first not in items or second not in items:
            continue
        a, b = items[first], items[second]
        same = torch.cumsum(a.shift.to(torch.int32), dim=1) == 0
        assert torch.equal(a.obs[same], b.obs[same]) and torch.equal(a.visible, b.visible)
    return items


def replay(base, seed, case):
    return apply_event(base.drive.numpy(), base.gap.numpy(), base.target.numpy(), base.valid.numpy(),
                       np.random.default_rng(seed), case, amp=(.50, 2.8))


def source_data(dataset, beijing):
    if dataset == 'synthetic':
        train = concat([synthetic(2048, TRAIN_SPLIT+i, c) for i,c in enumerate(
            ('jump','pulse','stationary','local_jump','sparse_jump','sparse_pulse'))])
        val = concat(list(paired_synthetic(288, VAL_SPLIT, ('jump','pulse','local_jump','stationary')).values()))
        meta = dict(source='generator', train_seed=TRAIN_SPLIT, val_seed=VAL_SPLIT)
    else:
        city = Beijing(beijing)
        rng = np.random.default_rng(TRAIN_SPLIT)
        sites = [k for k in city.tables if k not in HOLDOUT]
        recent = [city.series(rng, k, 'train', 768, False) for k in sites]
        held = [city.series(rng, k, 'val', 112, False) for k in sites]
        train = concat([*recent, *[replay(s.take(slice(0,384)), TRAIN_SPLIT+i, c)
                                  for i,s in enumerate(recent) for c in ('jump','pulse')]])
        val = concat([*held, *[replay(s.take(slice(0,72)), VAL_SPLIT+i, c)
                               for i,s in enumerate(held) for c in ('jump','pulse')]])
        meta = dict(source='Beijing', archive=file_hash(beijing), train_years=[2013,2015],
                    validation_year=2016, stations=sites, excluded=list(HOLDOUT),
                    channels=list(POLLUTANTS), center=city.center.tolist(), scale=city.scale.tolist())
    return train.to('cuda'), val.to('cuda'), meta


def load_seoul(path, center, scale, start='2019-10-01', stop='2020-01-01'):
    """2019 Q4 primary records, harmonized units and instrument-status masks."""
    labels = {9:'PM2.5', 8:'PM10', 3:'NO2', 5:'CO'}
    columns = ['Measurement date','Station code','Item code','Average value','Instrument status']
    with ZipFile(path) as archive:
        name = next(k for k in archive.namelist() if k.endswith('/Measurement_info.csv'))
        with archive.open(name) as f:
            kept = []
            for frame in pd.read_csv(f, usecols=columns, chunksize=350000):
                stamp = frame[columns[0]]
                mask = stamp.ge(start) & stamp.lt(stop) & frame[columns[2]].isin(labels)
                kept.append(frame.loc[mask])
    raw = pd.concat(kept, ignore_index=True)
    raw['time'] = pd.to_datetime(raw[columns[0]], format='%Y-%m-%d %H:%M')
    raw['instrument'] = raw[columns[2]].map(labels)
    raw['valid value'] = raw[columns[3]].where((raw[columns[4]] == 0) & (raw[columns[3]] >= 0))
    w = raw.pivot_table(index=[columns[1],'time'], columns='instrument', values='valid value', aggfunc='mean')
    index = pd.date_range(start, pd.Timestamp(stop)-pd.Timedelta(hours=1), freq='h')
    output = {}
    for site in sorted(raw[columns[1]].unique()):
        frame = w.loc[site].reindex(index).reindex(columns=list(POLLUTANTS))
        values = frame.to_numpy(copy=True)
        # Nominal conversion at 25 C/1 atm. Particulates already use micrograms/m3.
        values[:,2] *= 1000. * 46.0055/24.45
        values[:,3] *= 1000. * 28.01/24.45
        valid = np.isfinite(values)
        target = np.where(valid, (np.log1p(values)-center)/scale, 0.)
        drive = np.stack((np.sin(index.hour*np.pi/12), np.cos(index.hour*np.pi/12),
                          np.sin(index.dayofyear*2*np.pi/365.25), np.cos(index.dayofyear*2*np.pi/365.25)), -1)
        count = len(target)//LENGTH
        target = target[:count*LENGTH].reshape(count,LENGTH,CHANNELS)
        valid = valid[:count*LENGTH].reshape(count,LENGTH,CHANNELS)
        drive = drive[:count*LENGTH].reshape(count,LENGTH,4)
        gap = np.ones((count,LENGTH)); gap[:,0] = 0.
        jump = np.zeros_like(valid)
        jump[:,1:] = valid[:,1:] & valid[:,:-1] & (np.abs(np.diff(target, axis=1)) >= 1.)
        age = np.zeros_like(valid)
        for offset in range(1,6):
            age[:,offset:] |= jump[:,:-offset]
        output[str(site)] = sequence(drive, gap, target, valid, target, valid, age, np.zeros_like(valid))
    if len(output) != 25:
        raise ValueError(f'Expected all 25 Seoul stations, obtained {len(output)}')
    return output


def test_data(dataset, beijing, seoul):
    if dataset == 'synthetic':
        return paired_synthetic(1024, TEST_SPLIT, SYNTH_CASES), dict(test_seed=TEST_SPLIT, episode_count=1024)
    source = Beijing(beijing)
    outside = load_seoul(seoul, source.center, source.scale)
    batches = {}
    for i, (site, base) in enumerate(outside.items()):
        for c in REAL_VIEWS:
            batches[f'S{site}_{c}'] = base if c == 'natural' else replay(base, TEST_SPLIT+i, c)
    rng = np.random.default_rng(TEST_SPLIT)
    for k in HOLDOUT:
        batches[f'B{k}_natural'] = source.series(rng, k, 'test', 0, False)
    return batches, dict(seoul_sha256=file_hash(seoul), sites=list(outside), period='2019-Q4',
                         views=list(REAL_VIEWS), fault_status_excluded=True)
