"""Read the simple R XDR table in the published Herbert archive without R."""
import argparse
import gzip
import struct
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


class Reader:
    def __init__(self,data):
        self.data=data; self.i=7; self.refs=[]
        assert data.startswith(b'RDX3\nX\n') and self.int()==3
        self.int(); self.int(); self.bytes(self.int())

    def bytes(self,n):
        k=self.i; self.i+=n
        return self.data[k:self.i]

    def int(self):
        return struct.unpack('>i',self.bytes(4))[0]

    def read(self):
        pos=self.i; f=self.int(); k=f&255; attr=f&512; tag=f&1024
        if k in (0,254): return None
        if k==255: return self.refs[(f>>8 or self.int())-1]
        if k==1:
            value=self.read(); self.refs.append(value); return value
        if k==2:
            if attr: self.read()
            label=self.read() if tag else None
            return label,self.read(),self.read()
        if k==9:
            n=self.int()
            return self.bytes(n).decode('utf-8',errors='replace') if n>=0 else None
        if k in (10,13,14):
            n=self.int(); fmt='>f8' if k==14 else '>i4'
            value=np.frombuffer(self.bytes(n*(8 if k==14 else 4)),dtype=fmt).astype(np.float64 if k==14 else np.int32)
        elif k in (16,19,20):
            value=[self.read() for _ in range(self.int())]
        elif k==238:
            name=self.read(); d=self.read(); properties=self.read()
            if name[1] in ('compact_intseq','compact_realseq'):
                count,first,step=d
                return np.arange(int(count))*step+first
            raise ValueError((pos,k,name))
        else:
            raise ValueError((pos,k,f))
        if attr:
            props={}; c=self.read()
            while c is not None:
                name,v,c=c; props[name]=v
            if 'levels' in props:
                levels=props['levels']
                return [levels[i-1] if 1<=i<=len(levels) else None for i in value]
            if 'names' in props and k==19:
                return dict(zip(props['names'],value))
        return value


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    with ZipFile(args.archive) as z:
        name=next(n for n in z.namelist() if n.endswith('/data/herbert.rda'))
        _,columns,_=Reader(gzip.decompress(z.read(name))).read()
    table=pd.DataFrame(columns)
    print(table.shape,table.columns.tolist())
    for key in ('lev_label','tur_label','tur_type','wqi_id'):
        print(key,table[key].value_counts(dropna=False).head(12).to_dict())
    table.to_csv(args.out,index=False)
