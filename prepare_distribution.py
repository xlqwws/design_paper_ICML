"""Prepare timestamped packet-size and inter-arrival summaries for frozen evaluation."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from external_flow_validation import parse_time, save, sha
from dlvae_icml.data import FEATURE_ALIASES, normalize_name
from run_multiscale import morph


CIC_COLUMNS = ('fwd_packets', 'bwd_packets', 'fwd_bytes', 'bwd_bytes',
               'flowiatmean', 'flowiatstd', 'flowiatmin', 'flowiatmax',
               'packet_min', 'packet_max', 'packet_mean', 'packet_std')
SOURCE_DAYS = ('14-02-2018', '15-02-2018', '16-02-2018', '21-02-2018',
               '22-02-2018', '28-02-2018')


def representation(values, iat_to_ms):
    v = np.clip(np.nan_to_num(values, nan=0, posinf=0, neginf=0), 0, 1e10)
    iat = np.log1p(v[:, 4:8] * iat_to_ms)
    low, high, center, spread = v[:, 8:12].T
    # Ranges and deviations are stable under a constant header-length offset.
    lengths = np.log1p(np.column_stack((center, np.maximum(high - low, 0), spread,
                                       np.maximum(center - low, 0))))
    return np.column_stack((morph(v[:, :4]), iat, lengths)).astype('f')


def cic_file(path, is_udp):
    names = {normalize_name(s): s for s in pd.read_csv(path, nrows=0).columns}
    cols = [next(names[n] for n in FEATURE_ALIASES.get(k, [k]) if n in names) for k in CIC_COLUMNS]
    label, stamp, dur = (names[k] for k in ('label', 'timestamp', 'flowduration'))
    df = pd.read_csv(path, encoding='latin1', usecols=[*cols, label, stamp, dur], low_memory=False)
    start = parse_time(df[stamp], 'portmap' if is_udp else 'insdn')
    duration = pd.to_numeric(df[dur], errors='coerce')
    good = start.notna() & duration.between(0, 3.6e9) & df[label].notna()
    time = start[good].astype('int64').to_numpy() // 1000 + duration[good].round().astype('int64').to_numpy()
    values = df.loc[good, cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype='f')
    labels = df.loc[good, label].str.strip().str.casefold().to_numpy()
    benign = labels == 'benign'
    attack = np.isin(labels, ['udplag', 'udp-lag']) if is_udp else ~benign
    earlier = np.zeros(len(time), bool)
    if is_udp:
        cut = (int(start[good].astype('int64').min()) // 1000)
        cut = int(cut + .2 * (int(time.max()) - cut)) // 10000000 * 10000000
        earlier = time < cut
    audit = dict(input=path.name, sha256=sha(path), rows=len(df), valid=len(time),
                 time_start=int(time.min()), time_finish=int(time.max()),
                 normal=int(benign.sum()), attacks=int(attack.sum()),
                 numeric_nonfinite_by_feature=(~np.isfinite(values)).sum(0).tolist())
    return dict(x=representation(values, .001), time=time, capture=np.zeros(len(time), dtype='i'),
                benign=benign, attack=attack, earlier=earlier, row=np.flatnonzero(good)), audit


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--udp', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    for name, path, is_udp in [('udp_lag', a.udp, True)] + [
            (d, next(a.root.glob('*' + d + '*TrafficForML*.csv')), False) for d in SOURCE_DAYS]:
        data, audit = cic_file(path, is_udp)
        np.savez_compressed(a.out / (name + '.npz'), **data)
        save(a.out / (name + '.json'), audit)
        print(name, audit['valid'], audit['normal'], audit['attacks'], flush=True)


if __name__ == '__main__':
    main()
