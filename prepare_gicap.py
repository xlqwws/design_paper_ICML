"""Project labeled GICAP NFStream CSVs to the common packet/byte morphology."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from run_multiscale import morph
from external_flow_validation import save,sha

COLUMNS=['bidirectional_first_seen_ms','bidirectional_last_seen_ms','src2dst_packets','dst2src_packets',
         'src2dst_bytes','dst2src_bytes','label']

def one(f,group):
    header=pd.read_csv(f,nrows=0).columns
    identity='pcap_sha256' if 'pcap_sha256' in header else 'source_pcap'
    p=pd.read_csv(f,usecols=COLUMNS+[identity],low_memory=False)
    label=pd.to_numeric(p.label,errors='coerce')
    a=pd.to_numeric(p.bidirectional_first_seen_ms,errors='coerce')
    b=pd.to_numeric(p.bidirectional_last_seen_ms,errors='coerce')
    counts=p[COLUMNS[2:6]].apply(pd.to_numeric,errors='coerce')
    good=label.isin([0,1])&a.notna()&b.notna()&(a>1.e12)&(b>=a)&(b-a<=3600000)&counts.notna().all(1)&(counts>=0).all(1)
    s=p.loc[good,identity].astype(str).str.replace('\\','/',regex=False).str.rsplit('/',n=1).str[-1]
    assert s.nunique()==1,(f,s.nunique())
    y=label[good].to_numpy()==1
    end=b[good].astype('int64').to_numpy()*1000
    u,i=np.unique(end//60000000,return_inverse=True)
    att=np.bincount(i,weights=y)>0
    bg=np.bincount(i,weights=~y)>0
    m=(att&bg)[i]
    order=np.argsort(end,kind='stable')
    result=dict(x=morph(counts[good].to_numpy())[order],time=end[order],capture=np.full(len(end),group,dtype='i'),
                benign=(~y)[order],attack=y[order],mixed=m[order],row=np.flatnonzero(good)[order])
    info=dict(file=f.name,matched=len(y),excluded=int(len(p)-len(y)),normal=int((~y).sum()),attack=int(y.sum()),
        simultaneous_normal=int((m&~y).sum()),simultaneous_attack=int((m&y).sum()),
        simultaneous_minute_bins=int((att&bg).sum()),start=pd.Timestamp(end.min(),unit='us').isoformat(),
        finish=pd.Timestamp(end.max(),unit='us').isoformat(),capture_identity=s.iloc[0],
        identity_kind=identity,csv_sha256=sha(f))
    return result,info

def main():
    q=argparse.ArgumentParser()
    q.add_argument('--input',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
    a=q.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    audits={}
    origins=set()
    for section,prefix in [('commission',('Benign_IoT_','')),('holdout',('ICMP_FLOOD_','SYN_FLOOD_'))]:
        files=[f for f in sorted(a.input.glob('*.csv')) if f.name.startswith(tuple(x for x in prefix if x))]
        assert len(files)>=3,(section,len(files))
        out=[]
        meta=[]
        for index,f in enumerate(files):
            d,info=one(f,index)
            assert info['capture_identity'] not in origins,info
            origins.add(info['capture_identity'])
            if section=='commission':assert info['attack']==0
            out.append(d)
            meta.append(info)
            print(f.name,info['normal'],info['attack'],info['simultaneous_normal'],info['simultaneous_attack'],flush=True)
        joined={k:np.concatenate([v[k] for v in out]) for k in out[0]}
        if section=='commission':
            order=np.argsort(joined['time'],kind='stable')
            joined={k:v[order] for k,v in joined.items()}
        elif section=='holdout':
            assert sum(i['simultaneous_minute_bins'] for i in meta)>0
        np.savez_compressed(a.out/f'gicap_{section}.npz',**joined)
        audits[section]=meta
    save(a.out/'capture_audit.json',audits)
if __name__=='__main__':main()

