"""Prepare withheld IoT-PRISM CICIoMT UDP flow slices using published relative clocks."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from external_flow_validation import save, sha
from prepare_distribution import representation


FEATURES=['pkts_fwd','pkts_bwd','payload_fwd','payload_bwd',
          'iat_mean','iat_std','iat_min','iat_max','len_min','len_max','len_mean','len_std']


def one(path,groups):
    f=pd.read_csv(path,usecols=FEATURES+['capture','piece','record_id','minute','chain_age_s','chain_id',
                                      'label','sample_weight','proto'],low_memory=False)
    assert f['record_id'].is_unique
    assert f['chain_id'].nunique()==1
    age=f['chain_age_s'].to_numpy(dtype='f8')
    assert np.isfinite(age).all() and (age>=0).all()
    minute=f['minute'].to_numpy(dtype='i8')
    assert np.ptp(age/60-minute)<1.1
    time=np.ceil(age+1).astype('i8')*1000000
    labels=f.label.str.strip().str.casefold()
    y=labels.isin(['dos-udp','ddos-udp']).to_numpy()
    normal=labels.eq('benign').to_numpy()
    capture=np.array([groups.setdefault(name,len(groups)) for name in f['piece']],dtype='i')
    _,idx=np.unique(np.column_stack((capture,minute)),axis=0,return_inverse=True)
    both=(np.bincount(idx,weights=y)>0)&(np.bincount(idx,weights=normal)>0)
    mix=both[idx]
    weight=f['sample_weight'].to_numpy(dtype='f8')
    assert (weight>0).all() and np.all(weight[normal]==1)
    x=representation(f[FEATURES].to_numpy(dtype='f'),1000.)
    data=dict(x=x,time=time,capture=capture,benign=normal,attack=y,mixed=mix,
              udp=f.proto.astype(str).str.lower().isin(['17','udp']).to_numpy(),weight=weight,minute=minute,
              record_id=f['record_id'].to_numpy(dtype=str))
    info=dict(file=path.name,sha256=sha(path),records=len(f),benign=int(normal.sum()),udp=int(y.sum()),
        mixed_benign=int((normal&mix).sum()),mixed_udp=int((y&mix).sum()),mixed_minutes=int(both.sum()),
        weighted_udp=float(weight[y].sum()),first_relative=float(age.min()),last_relative=float(age.max()),
        original_label_counts=labels.value_counts().to_dict())
    return data,info


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--allow-partial',action='store_true',
                   help='Use at least four CRC-verified recordings if downloads of the rest fail')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    paths={}
    for root in a.input:
        for file in root.glob('TCP_IP-*DoS-UDP*.flows.csv.gz'):
            if file.name in paths:
                assert sha(file)==sha(paths[file.name])
            paths[file.name]=file
    assert len(paths)==12 or (a.allow_partial and len(paths)>=4), sorted(paths)
    groups={}
    chunks=[one(p,groups) for p in sorted(paths.values(),key=lambda p:p.name)]
    d={k:np.concatenate([f[k] for f,_ in chunks]) for k in chunks[0][0]}
    ids=d.pop('record_id')
    assert len(np.unique(ids))==len(ids)
    _,idx=np.unique(np.column_stack((d['capture'],d['minute'])),axis=0,return_inverse=True)
    both=(np.bincount(idx,weights=d['attack'])>0)&(np.bincount(idx,weights=d['benign'])>0)
    d['mixed']=both[idx]
    assert (d['attack']&d['mixed']).any() and (d['benign']&d['mixed']).any()
    np.savez_compressed(a.out/'iomt.npz',precision=np.array(1.),**d)
    save(a.out/'capture_audit.json',dict(release='IoT-PRISM v1.3, CICIoMT2024 archive',
       utc_available=False,clock='relative chain age; identical clock within each publisher PCAP piece',
       evaluation_unit='public one-second bidirectional flow slices',mixing='both labels in the same piece and publisher minute',
       count_basis='released flow slices; publisher attack weights are retained for metric sensitivity only',
       piece_ids=groups,unique_mixed_minutes=int(both.sum()),
       expected_recordings=12,available_recordings=len(chunks),captures=[m for _,m in chunks]))
    print('pieces',len(chunks),'all benign/UDP',int(d['benign'].sum()),int(d['attack'].sum()),
          'mixed benign/UDP',int((d['benign']&d['mixed']).sum()),int((d['attack']&d['mixed']).sum()),flush=True)


if __name__=='__main__':
    main()
