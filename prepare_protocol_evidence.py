"""Attach observed packet-structure fields to the existing frozen flow splits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from external_flow_validation import save, sha
from prepare_anchor_prism import COLUMNS, ICMP_CAL, UDP_FLOOD, compact
from run_distribution import load


FIELDS = ['frag_share', 'frag_orphan_share', 'frag_small_cnt']
UDP_LABEL = r'^(?:ddos|dos)[-_].*udp'


def attach(frame, label, original, output):
    frame = frame.drop_duplicates('record_id')
    old = load(original)
    checked, _ = compact(frame, label, 'mixed' not in old)
    for key in checked:
        np.testing.assert_array_equal(checked[key], old[key], err_msg=f'{original.name}: {key}')
    values = frame[FIELDS].apply(pd.to_numeric, errors='coerce').to_numpy(dtype='f')
    assert np.isfinite(values).all() and (values >= 0).all()
    assert (values[:, :2] <= 1).all() and (values[:, 2] <= frame.pkts_fwd + frame.pkts_bwd).all()
    # Normalize the small-fragment count so capture activity alone cannot drive it.
    values[:, 2] /= np.maximum(frame.pkts_fwd.to_numpy() + frame.pkts_bwd.to_numpy(), 1)
    np.savez_compressed(output / original.name, **old, protocol=values)
    print(original.name, len(values), flush=True)


def medical(members, old, out):
    files = sorted(members.glob('TCP_IP-*DoS-UDP*flows.csv.gz'))
    assert len(files) == 12
    frame = pd.concat([pd.read_csv(p, usecols=COLUMNS + FIELDS) for p in files], ignore_index=True)
    groups = [('iomt_train_ddos', 'DDoS', range(1, 5)), ('iomt_new_ddos', 'DDoS', range(5, 9)),
              ('iomt_held_dos', 'DoS', range(1, 5))]
    for tag, mode, ids in groups:
        pieces = [f'TCP_IP-{mode}-UDP{n}_train.pcap' for n in ids]
        attach(frame[frame.piece.isin(pieces)], UDP_LABEL, old / f'{tag}.npz', out)
    for n in range(1, 9):
        piece = f'TCP_IP-DDoS-ICMP{n}_train.pcap'
        p = next(members.glob(f'*__{piece}.flows.csv.gz'))
        d = pd.read_csv(p, usecols=COLUMNS + FIELDS)
        attach(d[d.piece.eq(piece)], UDP_LABEL, old / f'iomt_background_{n}.npz', out)


def industrial(members, old, out):
    retained = []
    # Previous full archive census recorded no matching rows in partitions 1–5.
    paths = sorted(members.glob('iiot2025_v13_part*.csv.gz'))
    assert len(paths) == 7
    for path in paths[-2:]:
        for d in pd.read_csv(path, usecols=COLUMNS + FIELDS, chunksize=135000):
            udp = d.capture.str.match(UDP_FLOOD, na=False) | d.label_capture.str.match(UDP_FLOOD, na=False)
            udp &= ~d.capture.str.casefold().str.startswith('benign', na=False)
            keep = udp | d.capture.str.match(ICMP_CAL, na=False)
            if keep.any():
                retained.append(d[keep])
    frame = pd.concat(retained, ignore_index=True)
    icmp = frame.capture.str.match(ICMP_CAL, na=False)
    data = frame[~icmp]
    save(out / 'industrial_sources.json', {p.name: sha(p) for p in paths})
    attach(data, UDP_LABEL + r'(?!.*frag)', old / 'iiot_udp_mixed.npz', out)
    frag = data.capture.str.contains('frag', case=False, na=False) | data.label_capture.str.contains('frag', case=False, na=False)
    attach(data[frag], UDP_LABEL + '.*frag', old.parent / 'anchor_fragment_ready/iiot_fragment_mixed.npz', out)
    for p in sorted(old.glob('iiot_cal_*.npz')):
        audit = load_json(p.with_suffix('.json'))
        captures = {g['name'] for g in audit['groups']}
        bg = frame[icmp]
        attach(bg[(bg.capture + ' | ' + bg.piece).isin(captures)], UDP_LABEL, p, out)


def load_json(path):
    import json
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, default=Path('work'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', choices=['medical', 'industrial'], required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    old = args.workspace / 'anchor_strict_data'
    if args.stage == 'medical':
        medical(args.workspace / 'anchor_iomt_members', old, args.out)
    else:
        industrial(args.workspace / 'anchor_iiot_members', old, args.out)


if __name__ == '__main__':
    main()
