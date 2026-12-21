"""Project CIC UDP archive sections to the common fourteen flow statistics."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from external_flow_validation import parse_time, save, sha
from dlvae_icml.data import FEATURE_ALIASES, normalize_name
from prepare_distribution import CIC_COLUMNS, representation
from get_udp_source import FILES


def read(path, group):
    names={normalize_name(n):n for n in pd.read_csv(path,nrows=0).columns}
    cols=[next(names[n] for n in FEATURE_ALIASES.get(k,[k]) if n in names) for k in CIC_COLUMNS]
    label, stamp, duration, protocol=[names[k] for k in ('label','timestamp','flowduration','protocol')]
    f=pd.read_csv(path,usecols=[*cols,label,stamp,duration,protocol],encoding='latin1',low_memory=False)
    start=parse_time(f[stamp],'portmap')
    missing=start.isna()
    start.loc[missing]=parse_time(f.loc[missing,stamp],'insdn')
    dur=pd.to_numeric(f[duration],errors='coerce')
    ok=start.notna() & dur.between(0,3.6e9) & f[label].notna()
    t=start[ok].astype('int64').to_numpy()//1000+dur[ok].round().to_numpy(dtype='int64')
    proto=pd.to_numeric(f.loc[ok,protocol],errors='coerce').eq(17).to_numpy()
    labels=f.loc[ok,label].str.strip().str.casefold()
    normal=labels.eq('benign').to_numpy()
    attack=(~normal)&proto
    x=representation(f.loc[ok,cols].apply(pd.to_numeric,errors='coerce').to_numpy(dtype='f'),.001)
    return dict(x=x,time=t,capture=np.full(len(t),group,'i'),benign=normal,attack=attack,udp=proto),dict(
        input=path.name,sha256=sha(path),valid=len(t),invalid=int((~ok).sum()),normal=int(normal.sum()),
        udp_normal=int((normal&proto).sum()),udp_attack=int(attack.sum()),
        labels=labels.value_counts().to_dict(),start=str(pd.Timestamp(t.min(),unit='us')),
        end=str(pd.Timestamp(t.max(),unit='us')))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--raw',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for name,(member,size) in FILES.items():
        paths=sorted(a.raw.glob(name+'_?.csv'))
        if not paths:
            continue
        chunks=[read(path,i) for i,path in enumerate(paths)]
        data={k:np.concatenate([r[k] for r,_ in chunks]) for k in chunks[0][0]}
        np.savez_compressed(a.out/f'{name}.npz',**data)
        metadata=dict(upstream=member,upstream_bytes=size,sections=[x for _,x in chunks])
        save(a.out/f'{name}.json',metadata)
        print(name,int(data['benign'].sum()),int(data['attack'].sum()),flush=True)


if __name__=='__main__':
    main()
