"""Build strict IoT-PRISM source and target tables from one extraction release."""
import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd
from external_flow_validation import save,sha
from prepare_distribution import representation
from prepare_prism_tail import FEATURES


COLUMNS=FEATURES+['capture','piece','chain_id','chain_age_s','minute','sample_weight',
                  'record_id','label','label_capture','label_behaviour','split']
UDP_FLOOD=re.compile(r'^(?:ddos|dos)[-_].*udp',re.I)
ICMP_CAL=re.compile(r'^(?:ddos|dos)[-_]icmp(?:[-_]flood)?$',re.I)


def source_group(f,pieces,positive):
    good=f['piece'].isin(pieces)
    f=f.loc[good].copy()
    return compact(f,positive,keep_all=True)


def compact(f,positive,keep_all):
    f=f.drop_duplicates('record_id')
    labels=f['label_behaviour'].fillna(f['label']).str.casefold()
    y=labels.str.match(positive,case=False).to_numpy()
    ben=labels.eq('benign').to_numpy()
    age=f['chain_age_s'].to_numpy('f8')
    assert np.isfinite(age).all() and (age>=0).all()
    minute=f['minute'].to_numpy('i8')
    piece=f['piece'].astype(str).to_numpy()
    capture_names=[str(c)+' | '+str(p) for c,p in zip(f['capture'],piece)]
    groups,cap=np.unique(capture_names,return_inverse=True)
    _,m=np.unique(np.column_stack((cap,minute)),axis=0,return_inverse=True)
    mixed=((np.bincount(m,weights=y)>0)&(np.bincount(m,weights=ben)>0))
    stat=[]
    for i,name in enumerate(groups):
        ix=cap==i
        stat.append(dict(id=i,name=str(name),n=int(ix.sum()),normal=int((ix&ben).sum()),
              attacks=int((ix&y).sum()),normal_mixed=int((ix&mixed[m]&ben).sum()),
              attacks_mixed=int((ix&mixed[m]&y).sum()),minutes=int(np.unique(minute[ix]).size)))
    w=f['sample_weight'].to_numpy('f8')
    d=dict(x=representation(f[FEATURES].to_numpy('f'),1000.),
           time=np.ceil(age+1).astype('i8')*1000000,capture=cap.astype('i'),benign=ben,attack=y,
           weight=w,minute=minute,precision=np.array(1.))
    if not keep_all:
        d['mixed']=mixed[m]
    return d,stat


def write(out,name,d,stat,source):
    assert len(d['time']) and d['benign'].any(),name
    np.savez_compressed(out/(name+'.npz'),**d)
    save(out/(name+'.json'),dict(groups=stat,source=source,normal=int(d['benign'].sum()),
          attack=int(d['attack'].sum()),mixed_normal=int((d['benign']&d.get('mixed',False)).sum()),
          mixed_attack=int((d['attack']&d.get('mixed',False)).sum())))
    print(name,len(d['time']),int(d['benign'].sum()),int(d['attack'].sum()),flush=True)


def iom(in_dir,out):
    all_udp=sorted(in_dir.glob('TCP_IP-*DoS-UDP*flows.csv.gz'))
    assert len(all_udp)==12
    combined=pd.concat([pd.read_csv(p,usecols=COLUMNS) for p in all_udp],ignore_index=True)
    assert combined['record_id'].is_unique
    names={
      'iomt_train_ddos':([f'TCP_IP-DDoS-UDP{i}_train.pcap' for i in range(1,5)],True),
      'iomt_new_ddos':([f'TCP_IP-DDoS-UDP{i}_train.pcap' for i in range(5,9)],False),
      'iomt_held_dos':([f'TCP_IP-DoS-UDP{i}_train.pcap' for i in range(1,5)],False),
    }
    for name,(pieces,keep) in names.items():
        d,meta=compact(combined[combined['piece'].isin(pieces)],r'^(?:ddos|dos)[-_].*udp',keep)
        assert int(d['attack'].sum())>0
        write(out,name,d,meta,{p.name:sha(p) for p in all_udp})
    for n in range(1,9):
        piece=f'TCP_IP-DDoS-ICMP{n}_train.pcap'
        p=next(in_dir.glob(f'*__{piece}.flows.csv.gz'))
        f=pd.read_csv(p,usecols=COLUMNS)
        d,meta=source_group(f,[piece],r'^(?:ddos|dos)[-_].*udp')
        assert not d['attack'].any()
        write(out,f'iomt_background_{n}',d,meta,{p.name:sha(p)})


def industrial(in_dir,out,scan_only):
    paths=sorted(in_dir.glob('iiot2025_v13_part*.csv.gz'))
    assert paths and (scan_only or len(paths)==7),len(paths)
    side=out/'industrial_cache_v2'
    side.mkdir(exist_ok=True)
    input_hashes={}
    for p in paths:
        key=p.name.split('.csv')[0]
        file=side/(key+'.csv.gz')
        input_hashes[p.name]=sha(p)
        if file.exists():
            assert (side/(key+'.sha256')).read_text()==input_hashes[p.name]
            continue
        retained=[]
        for c in pd.read_csv(p,usecols=COLUMNS,chunksize=135000):
            # Original UDP recordings may contain genuine normal rows. Matched benign copies
            # retain their benign capture identifier and are excluded from this test.
            b=c['capture'].str.match(UDP_FLOOD,na=False) | c['label_capture'].str.match(UDP_FLOOD,na=False)
            b &= ~c['capture'].str.casefold().str.startswith('benign',na=False)
            b |= c['capture'].str.match(ICMP_CAL,na=False)
            if b.any():
                retained.append(c[b])
        table=pd.concat(retained,ignore_index=True) if retained else pd.DataFrame(columns=COLUMNS)
        table.to_csv(file,index=False)
        (side/(key+'.sha256')).write_text(input_hashes[p.name])
        print('screened',p.name,sum(len(x) for x in retained),flush=True)
    if scan_only:
        return
    data=pd.concat([pd.read_csv(side/(p.name.split('.csv')[0]+'.csv.gz')) for p in paths],ignore_index=True)
    assert len(data)
    bg=data[data['capture'].str.match(ICMP_CAL,na=False)]
    data=data[~data['capture'].str.match(ICMP_CAL,na=False)]
    d,meta=compact(data,r'^(?:ddos|dos)[-_].*udp(?!.*frag)',False)
    assert (d['mixed']&d['attack']).any()
    write(out,'iiot_udp_mixed',d,meta,input_hashes)
    # UDP fragmentation is absent from the strict source attack family.
    fragment=data[data['capture'].str.contains('frag',case=False,na=False) |
                  data['label_capture'].str.contains('frag',case=False,na=False)]
    if len(fragment):
        fd,fm=compact(fragment,r'^(?:ddos|dos)[-_].*udp.*frag',False)
        if (fd['mixed']&fd['attack']).any():
            write(out,'iiot_fragment_mixed',fd,fm,input_hashes)
    for tag in ('dos','ddos'):
        good=bg['capture'].str.casefold().str.startswith(tag+'-')
        good |= bg['capture'].str.casefold().str.startswith(tag+'_')
        options=bg[good]
        counts=options[options['label_behaviour'].fillna(options['label']).str.casefold().eq('benign')].groupby('piece').size()
        # Choose commissioning captures by publisher piece identity and a minimum benign count.
        candidates=sorted(counts[counts>=500].index)
        for i,target in enumerate(candidates[:2]):
            calibration,stat=compact(options[options['piece'].eq(target)],r'^(?:ddos|dos)[-_].*udp',True)
            assert not calibration['attack'].any()
            assert not set(stat[j]['name'] for j in range(len(stat))) & {r['name'] for r in meta}
            write(out,f'iiot_cal_{tag}_{i}',calibration,stat,input_hashes)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['iom','industrial'],required=True)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--scan-only',action='store_true')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    if a.stage=='iom':
        iom(a.input,a.out)
    else:
        industrial(a.input,a.out,a.scan_only)


if __name__=='__main__':
    main()
