"""Prepare the independent ACI-IoT UDP test from publisher flow labels and timesheets."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from external_flow_validation import save, sha
from prepare_distribution import representation


FEATURES = ['Total Fwd Packet','Total Bwd packets','Total Length of Fwd Packet','Total Length of Bwd Packet',
            'Flow IAT Mean','Flow IAT Std','Flow IAT Min','Flow IAT Max',
            'Packet Length Min','Packet Length Max','Packet Length Mean','Packet Length Std']
NORMAL_DAYS = ['2023-10-31','2023-11-03']
UDP_DAY = '2023-11-01'


def to_start(text):
    # The publisher uses DD/MM for benign days and YYYY-DD-MM for November attack days.
    # Explicit corrections follow the dated collection sheets and avoid locale heuristics.
    t = text.str.replace(r'^2023-01-11', '2023-11-01', regex=True)
    t = t.str.replace(r'^2023-02-11', '2023-11-02', regex=True)
    iso = pd.to_datetime(t, format='%Y-%m-%d %H:%M:%S', errors='coerce')
    slash = iso.isna()
    iso.loc[slash] = pd.to_datetime(t[slash], format='%d/%m/%Y %I:%M:%S %p', errors='coerce')
    return iso


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    path = a.input/'aci-flow.download'
    sheets = [a.input / f'timesheet-{key}.download' for key in ('Benign 1','DoS','Benign 2')]
    assert [p.read_text().splitlines()[0].split(',')[0] for p in sheets] == ['10/31/2023','11/1/2023','11/3/2023']
    assert 'UDP Flood' in sheets[1].read_text()
    f = pd.read_csv(path,compression='zip',usecols=FEATURES+['Label','Connection Type','Timestamp','Flow Duration'])
    start = to_start(f['Timestamp'])
    duration = pd.to_numeric(f['Flow Duration'],errors='coerce')
    label = f.Label.str.strip().str.casefold()
    good = start.notna() & duration.between(0, 3.6e9) & label.notna() & f['Connection Type'].isin(['wired','wireless'])
    udp = label == 'udp flood'
    benign = label == 'benign'
    assert udp.any() and start[udp].dt.strftime('%Y-%m-%d').eq(UDP_DAY).all()
    assert start[udp].dt.strftime('%H:%M').between('10:54','11:21').all()
    details = {}
    for section,day in [('commission',NORMAL_DAYS[0]),('test',UDP_DAY),('normal_transfer',NORMAL_DAYS[1])]:
        in_day = start.dt.strftime('%Y-%m-%d') == day
        select = in_day.copy()
        if section == 'test':
            select &= start.dt.strftime('%H:%M').between('10:48','11:21')
        else:
            assert benign[select].all()
        selected = select & good
        b = start[selected].to_numpy(dtype='datetime64[us]').astype('int64')
        t = b + duration[selected].round().to_numpy(dtype='int64')
        values = f.loc[selected,FEATURES].apply(pd.to_numeric,errors='coerce').to_numpy(dtype='f')
        wireless = f.loc[selected,'Connection Type'].eq('wireless').to_numpy()
        label_b = benign[selected].to_numpy()
        label_a = udp[selected].to_numpy()
        capture = wireless.astype('i')
        if section != 'test':
            # Preserve the monitor stream and its non-overlapping morning/afternoon batch.
            capture += 2*(start[selected].dt.hour.to_numpy() >= 12)
        _, groups = np.unique(np.column_stack((capture,t//60000000)),axis=0,return_inverse=True)
        mixed_bins = (np.bincount(groups,weights=label_a)>0) & (np.bincount(groups,weights=label_b)>0)
        mix = mixed_bins[groups]
        if section == 'test':
            assert mix.any() and (mix & label_a).any() and (mix & label_b).any()
        np.savez_compressed(a.out/f'{section}.npz', x=representation(values,.001), time=t,
            capture=capture, benign=label_b, attack=label_a, mixed=mix, row=np.flatnonzero(selected),precision=np.array(1.))
        details[section] = dict(date=day, n=int(selected.sum()), normal=int(label_b.sum()), udp=int(label_a.sum()),
            mixed_benign=int((mix & label_b).sum()), mixed_udp=int((mix & label_a).sum()),
            mixed_minutes_by_monitor=int(mixed_bins.sum()), earliest=str(pd.Timestamp(t.min(),unit='us')),
            latest=str(pd.Timestamp(t.max(),unit='us')), rejected=int((select & ~good).sum()),
            captures={str(int(c)):int((capture==c).sum()) for c in np.unique(capture)})
        print(section,details[section],flush=True)
    save(a.out/'capture_audit.json',dict(site='Army Cyber Institute IoT Research Lab; ACI-IoT-2023',
        dated_timesheets={p.name:sha(p) for p in sheets},archive_sha256=sha(path),groups=details,
        time_basis='publisher local clock, 1 second starts plus duration in microseconds',
        mixing='same monitor stream and same completion minute; no joining of captures'))


if __name__ == '__main__':
    main()
