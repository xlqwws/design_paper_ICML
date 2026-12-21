"""Read selected public IoT-PRISM members without downloading the full release ZIP."""
import argparse
import io
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import time
import urllib.error
import urllib.request
import zipfile
import zlib


BASE='https://zenodo.org/records/24382005/files/'


class RemoteZip(io.RawIOBase):
    def __init__(self, name, use_api=False):
        self.url=(f'https://zenodo.org/api/records/24382005/files/{name}/content'
                  if use_api else BASE+name)
        self.offset=0
        self.start=-1
        self.data=b''
        with self.request('bytes=-262144') as response:
            match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers['Content-Range'])
            if response.status != 206 or match is None:
                raise OSError('The release server did not return a valid range')
            self.start, end, self.size=map(int,match.groups())
            self.data=response.read()
            if len(self.data) != end-self.start+1:
                raise OSError('Truncated ZIP directory range')

    def request(self, interval):
        for attempt in range(3):
            try:
                return urllib.request.urlopen(urllib.request.Request(self.url,headers={'Range':interval}),timeout=24)
            except (urllib.error.URLError,TimeoutError):
                if attempt==2:
                    raise
                time.sleep(1+attempt)

    def prefetch(self,start,length):
        end=min(self.size,start+length)-1
        with self.request(f'bytes={start}-{end}') as response:
            if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{self.size}':
                raise OSError('Release server returned an unexpected ZIP range')
            self.data=response.read()
        self.start=start
        if len(self.data)!=end-start+1:
            raise OSError('Truncated ZIP member range')

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self,offset,whence=0):
        result=(0,self.offset,self.size)[whence]+offset
        if result<0:
            raise OSError('Negative ZIP position')
        self.offset=result
        return result

    def read(self,n=-1):
        n=min(self.size-self.offset,n if n>=0 else self.size)
        if n<=0:
            return b''
        end=self.offset+n
        if self.offset<self.start or end>self.start+len(self.data):
            stop=min(self.size,end+262144)-1
            self.prefetch(self.offset,stop-self.offset+1)
        block=self.data[self.offset-self.start:end-self.start]
        self.offset=end
        if len(block)!=n:
            raise OSError('Truncated ZIP member range')
        return block


def stored_prefix(path,out,regex,extract):
    """Read only complete, CRC-verified ZIP_STORED members in a partial download."""
    limit=path.stat().st_size
    with path.open('rb') as f:
        while f.tell()+30<=limit:
            header=struct.unpack('<4s5H3I2H',f.read(30))
            if header[0]!=b'PK\x03\x04':
                break
            flag,method,crc,size,name_len,extra_len=header[2],header[3],header[6],header[7],header[9],header[10]
            if flag & 8 or method!=0 or size==0xffffffff:
                raise OSError('Public ZIP prefix contains an unsupported local member descriptor')
            name=f.read(name_len).decode('utf-8')
            f.seek(extra_len,1)
            end=f.tell()+size
            if end>limit:
                break
            if regex.search(name) and not name.endswith('/'):
                data=f.read(size)
                if (zlib.crc32(data)&0xffffffff)!=crc:
                    raise OSError('CRC mismatch for '+name)
                print(name,size,hex(crc),flush=True)
                if extract:
                    out.mkdir(parents=True,exist_ok=True)
                    dest=out/PurePosixPath(name).name
                    if not dest.is_file():
                        tmp=dest.with_suffix(dest.suffix+'.partial')
                        tmp.write_bytes(data)
                        tmp.replace(dest)
                    elif dest.read_bytes()!=data:
                        raise OSError('A previously verified member differs from the ZIP prefix')
            f.seek(end)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--archive',choices=['ciciot2023_v13.zip','ciciomt2024_v13.zip','iiot2025_v13.zip'],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--match',required=True)
    p.add_argument('--extract',action='store_true')
    p.add_argument('--local',type=Path,help='Read an already downloaded copy of the public archive')
    p.add_argument('--api',action='store_true',help='Use the public Zenodo file API')
    p.add_argument('--scan-prefix',action='store_true',help='Validate complete stored members in an unfinished local download')
    a=p.parse_args()
    regex=re.compile(a.match,re.I)
    if a.scan_prefix:
        if a.local is None:
            p.error('--scan-prefix requires --local')
        stored_prefix(a.local,a.out,regex,a.extract)
        return
    remote=RemoteZip(a.archive,a.api) if a.local is None else None
    with zipfile.ZipFile(remote if remote is not None else a.local) as z:
        for f in z.infolist():
            if f.is_dir() or not regex.search(f.filename):
                continue
            print(f.filename,f.file_size,hex(f.CRC),flush=True)
            if a.extract:
                name=PurePosixPath(f.filename).name
                a.out.mkdir(parents=True,exist_ok=True)
                dest=a.out/name
                if dest.is_file() and dest.stat().st_size==f.file_size:
                    continue
                tmp=dest.with_suffix(dest.suffix+'.partial')
                if remote is not None:
                    remote.prefetch(f.header_offset, f.compress_size+4096)
                with z.open(f) as source,tmp.open('wb') as target:
                    shutil.copyfileobj(source,target)
                tmp.replace(dest)


if __name__=='__main__':
    main()
