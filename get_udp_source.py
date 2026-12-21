"""Retrieve timestamp-preserving CSV sections from the public CICDDoS2019 mirror."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import urllib.request


URL = 'https://huggingface.co/datasets/baalajimaestro/CICDDoS2019/resolve/1b3677e/'
FILES = {'ntp':('01-12/DrDoS_NTP.csv',645008606),
         'ssdp':('01-12/DrDoS_SSDP.csv',1252686219),
         'ldap':('01-12/DrDoS_LDAP.csv',917302277),
         'udp':('01-12/DrDoS_UDP.csv',1506039371),
         'netbios_cal':('03-11/NetBIOS.csv',1418468105),
         'mssql_cal':('03-11/MSSQL.csv',2386225228)}
WIDTH = 32000000


def byte_range(member,size,begin,end):
    req=urllib.request.Request(URL+member,headers={'Range':f'bytes={begin}-{end}'})
    with urllib.request.urlopen(req,timeout=85) as r:
        expected=f'bytes {begin}-{end}/{size}'
        if r.status!=206 or r.headers.get('Content-Range')!=expected:
            raise OSError(f'Unverified mirror range for {member} ({r.status})')
        data=r.read()
    if len(data)!=end-begin+1:
        raise OSError(f'Truncated mirror range for {member}')
    return data


def download(root,name):
    member,size=FILES[name]
    first=root/f'{name}_0.csv'
    if not first.exists():
        data=byte_range(member,size,0,WIDTH-1)
        first.with_suffix('.partial').write_bytes(data[:data.rfind(b'\n')+1])
        first.with_suffix('.partial').replace(first)
    with first.open('rb') as f:
        header=f.readline()
    for n, start in enumerate((size//2,size-WIDTH),1):
        path=root/f'{name}_{n}.csv'
        if path.exists():
            continue
        data=byte_range(member,size,start,min(size-1,start+WIDTH-1))
        last=len(data) if start+WIDTH==size else data.rfind(b'\n')+1
        tmp=path.with_suffix('.partial')
        with tmp.open('wb') as f:
            f.write(header)
            f.write(data[data.find(b'\n')+1:last])
        tmp.replace(path)
    print(name, member,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--names',nargs='+',choices=list(FILES),default=list(FILES))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda n: download(a.out,n),a.names))


if __name__=='__main__':
    main()
