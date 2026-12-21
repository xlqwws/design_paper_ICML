"""Locked ISCX June 14 thresholds replayed on an officially normal June 16 export."""
import re
from pathlib import Path
from run_prospective import ROOT,argparse,json,np,torch,dump,verify,digest,windows,raw_scores,evidence,stats,ConformalCalibrator
from prepare_prospective import pack,file_hash
import hashlib

def normal_day(root,cfg):
    end_pattern=re.compile(rb'(2010-06-\d\dT\d\d:\d\d:\d\d),(2010-06-\d\dT\d\d:\d\d:\d\d)(?:,Normal)?\s*$')
    origin=np.datetime64('2010-06-16T00:00:00','s').astype('int64')
    rows=[];history={};seen=set()
    for suffix in ('2','3'):
        p=next(root.glob('*Jun16-'+suffix+'Flows.csv'))
        n=bad=dups=0
        with p.open('rb') as h:
            next(h)
            for line in h:
                n+=1
                m=end_pattern.search(line)
                if not m or m[2][:10]!=b'2010-06-16':
                    bad+=1
                    continue
                fields=line.split(b',',5)
                try:x=[float(fields[i]) for i in (4,3,1,2)]
                except (ValueError,IndexError):
                    bad+=1
                    continue
                token=hashlib.blake2b(line.rstrip(),digest_size=16).digest()
                if token in seen:
                    dups+=1
                    continue
                seen.add(token)
                rows.append((m[1].decode(),m[2].decode(),x))
        history[p.name]=dict(rows=n,excluded=bad,duplicates=dups,sha256=file_hash(p))
    s,t,x=zip(*rows)
    s=np.array(s,dtype='datetime64[s]').astype('int64')
    t=np.array(t,dtype='datetime64[s]').astype('int64')
    result,labels,info=pack(s,t,np.array(x),np.full(len(rows),'Normal'),cfg['bin_seconds'],86400//cfg['bin_seconds'],origin)
    return result,labels,dict(files=history,**info)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path('D:/dataset/iscx2012'))
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    cfg=json.loads((ROOT/'configs/prospective.json').read_text())
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    verify(args,cfg)
    accepted=json.loads((args.out/'commissioned.json').read_text())
    x,y,info=normal_day(args.root,cfg)
    q,end,_=windows(x,0,len(x),cfg['window'])
    result=[];saved={}
    for domain in ('source','target'):
        cp=args.out/f'commission_{domain}.npz'
        assert digest(cp)==accepted[domain]['sha256']
        with np.load(cp) as z:
            ref={k[4:]:z[k] for k in z.files if k.startswith('ref_')}
            score=evidence(ref,raw_scores(args,cfg,z['fit'],q))
            for kind,s in score.items():
                for policy,alpha in [('nominal',cfg['alpha']),('conservative',cfg['conservative_alpha'])]:
                    cal=ConformalCalibrator(alpha).fit(z['cal_'+kind])
                    alarm=(cal.predict(s)==1)&(y['n'][end]>0)
                    row=stats({k:v[end] for k,v in y.items()},alarm,s,end)
                    result.append(dict(commission=domain,method=kind,policy=policy,**row))
                    saved[f'{domain}__{kind}__{policy}_score']=s
                    saved[f'{domain}__{kind}__{policy}_alert']=alarm
    np.savez_compressed(args.out/'iscx_normal_day_ledger.npz',bin=end,**saved)
    dump(args.out/'iscx_normal_day.json',dict(info=info,results=result))
if __name__=='__main__':main()

