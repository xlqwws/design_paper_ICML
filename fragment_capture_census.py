"""Count released benign and attack fragment observations without publishing traffic."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from external_flow_validation import save, sha


FRAGMENT = ['frag_share', 'frag_orphan_share', 'frag_small_cnt']
META = ['capture', 'piece', 'label', 'label_behaviour', 'label_rule']


def census(path):
    counts = {}
    for frame in pd.read_csv(path, usecols=META+FRAGMENT, chunksize=170000):
        fragment = frame.frag_share.gt(0)
        labels = frame.label_behaviour.fillna(frame.label).str.casefold()
        benign = labels.eq('benign')
        flags = frame[['capture','piece']].assign(label=labels, fragments=fragment.astype(int),
                orphan=(fragment&frame.frag_orphan_share.gt(0)).astype(int),
                short=(fragment&frame.frag_small_cnt.gt(0)).astype(int), records=1)
        grouped = flags.groupby(['capture','piece','label'])[['fragments','orphan','short','records']].sum()
        for key, row in grouped.iterrows():
            t=tuple(str(v) for v in key)
            values=counts.setdefault(t,[0,0,0,0])
            for i,v in enumerate(row):
                values[i]+=int(v)
    print(path.name, len(counts), sum(v[0] for k,v in counts.items() if k[-1]=='benign'), flush=True)
    return str(path),sha(path),counts


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--glob',default='*.csv.gz')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    paths=sorted(a.input.glob(a.glob))
    assert paths,a.input
    with ThreadPoolExecutor(max_workers=2) as pool:
        parts=list(pool.map(census,paths))
    merged={}
    for _,_,records in parts:
        for k,v in records.items():
            prior=merged.setdefault(k,[0,0,0,0])
            for j,n in enumerate(v):
                prior[j]+=n
    save(a.out,dict(sources={p:h for p,h,_ in parts},records=[
       dict(capture=k[0],piece=k[1],label=k[2],frag=v[0],orphan=v[1],short=v[2],n=v[3])
       for k,v in sorted(merged.items())]))


if __name__=='__main__':
    main()
