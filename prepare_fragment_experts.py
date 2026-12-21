"""Prepare disjoint fragment evidence training and same-extractor capture tests."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from external_flow_validation import save, sha
from prepare_anchor_prism import COLUMNS, compact


EXTRA=['frag_share','frag_orphan_share','frag_small_cnt','ctx_dst_frag_share',
       'ctx_all_frag_share','ctx_dst_n_src','payload_std']
OLD_FIVE=('accelerometer-sensor','light-sensor','myq-camera','plug-flame','rfid-sensor')
NORMAL_REFERENCE=('attack_recon_port-scan_edge1.pcap','attack_recon_port-scan_switch.pcap')
NORMAL_TEST=('attack_dos_icmp-flood_wisenet-camera.pcap','attack_dos_icmp-frag-flood_wisenet-camera.pcap')


def transform(f):
    v=f[EXTRA].to_numpy('f')
    assert np.isfinite(v[:,:3]).all() and (v[:,:3]>=0).all()
    missing=~np.isfinite(v[:,3:]) | (v[:,3:]<0)
    v[:,3:]=np.where(missing,0.,v[:,3:])
    v[:,2]/=np.maximum(1,f.pkts_fwd.to_numpy()+f.pkts_bwd.to_numpy())
    v[:,5:]=np.log1p(v[:,5:])
    return np.column_stack((v,missing.astype('f')))


def output(frame,out,name,rule,orig=None):
    frame=frame.drop_duplicates('record_id')
    d,groups=compact(frame,rule,keep_all=False)
    if orig is not None:
        with np.load(orig) as source:
            for key,v in d.items():
                np.testing.assert_array_equal(v,source[key],err_msg=key)
    d['protocol']=transform(frame)
    d['label_rule']=frame.label_rule.to_numpy('i')
    np.savez_compressed(out/(name+'.npz'),**d)
    save(out/(name+'.json'),dict(groups=groups,
        benign_frag=int((d['benign']&(d['protocol'][:,0]>0)).sum()),
        positive=int(d['attack'].sum()),negative=int(d['benign'].sum()),
        capture_ids=[g['name'] for g in groups]))
    print(name,len(frame),int(d['attack'].sum()),int((d['benign']&(d['protocol'][:,0]>0)).sum()),flush=True)


def udp_medical(w,out):
    root=w/'anchor_iomt_members'
    paths=sorted(root.glob('TCP_IP-DDoS-UDP__*flows.csv.gz'))
    f=pd.concat([pd.read_csv(p,usecols=COLUMNS+EXTRA+['label_rule']) for p in paths],ignore_index=True)
    use=f.piece.isin([f'TCP_IP-DDoS-UDP{k}_train.pcap' for k in range(1,5)])
    output(f[use],out,'source_udp',r'^(?:ddos|dos)[-_].*udp')


def industry(w,out):
    root=w/'anchor_iiot_members'
    files=sorted(root.glob('iiot2025_v13_part*.csv.gz'))
    assert len(files)==7
    merged=[]
    for p in files[4:]:
        for d in pd.read_csv(p,usecols=COLUMNS+EXTRA+['label_rule'],chunksize=140000):
            cap=d.capture.str.casefold()
            keep=d.piece.isin(NORMAL_REFERENCE+NORMAL_TEST)
            udp=d.capture.str.contains('udp.*frag',case=False,na=False)|d.label_capture.str.contains('udp.*frag',case=False,na=False)
            keep |= udp & ~cap.str.startswith('benign')
            keep |= cap.str.match(r'^(?:ddos|dos)-icmp-frag-flood$')
            keep |= d.piece.isin(['attack_ddos_icmp-flood_accelerometer-sensor.pcap','attack_ddos_icmp-flood_ap.pcap',
                                  'attack_dos_icmp-flood_accelerometer-sensor.pcap','attack_dos_icmp-flood_ap.pcap'])
            if keep.any():
                merged.append(d[keep])
    f=pd.concat(merged,ignore_index=True)
    output(f[f.piece.isin(NORMAL_REFERENCE)],out,'normal_reference',r'^never$')
    output(f[f.piece.isin(NORMAL_TEST)],out,'new_normal_test',r'^dos-icmp(?:-frag)?-flood$')
    other=f.capture.str.casefold().eq('ddos-icmp-frag-flood')
    group_names=sorted(f.loc[other,'piece'].unique())
    output(f[other&f.piece.isin(group_names[:6])],out,'icmp_fragment_source',r'^(?:ddos|dos)-icmp-frag-flood$')
    frag=f.capture.str.contains('udp.*frag',case=False,na=False)|f.label_capture.str.contains('udp.*frag',case=False,na=False)
    output(f[frag],out,'industrial_replay',r'^(?:ddos|dos)[-_].*udp.*frag',
           w/'anchor_fragment_ready/iiot_fragment_mixed.npz')
    for p in sorted((w/'anchor_strict_data').glob('iiot_cal_*.json')):
        import json
        names={r['name'] for r in json.loads(p.read_text())['groups']}
        output(f[(f.capture+' | '+f.piece).isin(names)],out,p.stem,r'^never$')
    save(out/'industry_hashes.json',{p.name:sha(p) for p in files})


def consumer(roots,out):
    files={p.name:p for r in roots for p in r.glob('*UDP_Fragmentation*.flows.csv.gz')}
    assert len(files)>=2
    frames=[pd.read_csv(p,usecols=COLUMNS+EXTRA+['label_rule']) for p in sorted(files.values())]
    f=pd.concat(frames,ignore_index=True)
    pieces={p.name.split('__')[-1].split('.flows')[0] for p in files.values()}
    output(f[f.piece.isin(pieces)],out,'new_consumer',r'^(?:ddos|dos)[-_].*udp.*fragmentation')
    save(out/'consumer_hashes.json',{p.name:sha(p) for p in files.values()})


def consumer_calibration(root,out):
    path=next(root.glob('*BenignTraffic3.pcap.flows.csv.gz'))
    frame=pd.read_csv(path,usecols=COLUMNS+EXTRA+['label_rule'])
    # Reserve a fixed chronological prefix of a separate all-normal recording.
    frame=frame.sort_values('chain_age_s',kind='stable').iloc[:100000]
    output(frame,out,'consumer_cal',r'^never$')
    save(out/'consumer_cal_hash.json',{path.name:sha(path)})


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workspace',type=Path,default=Path('work'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=['industry','medical','consumer','consumer-cal'],required=True)
    p.add_argument('--consumer',type=Path,nargs='*',default=[])
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    if a.stage=='consumer-cal':
        consumer_calibration(a.workspace/'new_frag_iot',a.out)
    elif a.stage=='consumer':
        consumer(a.consumer,a.out)
    elif a.stage=='industry':
        industry(a.workspace,a.out)
    else:
        udp_medical(a.workspace,a.out)


if __name__=='__main__':
    main()
