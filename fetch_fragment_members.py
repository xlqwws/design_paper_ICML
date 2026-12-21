"""Fetch selected public members using a downloaded ZIP central directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path, PurePosixPath
import re
import struct
import subprocess
import zipfile
import zlib


SIZE=5405243958
URL='https://zenodo.org/records/24382005/files/ciciot2023_v13.zip?download=1'


class DirectoryView(io.RawIOBase):
    def __init__(self,path):
        self.tail=path.read_bytes()
        self.offset=0
        self.start=SIZE-len(self.tail)

    def seek(self,n,whence=0):
        self.offset=(0,self.offset,SIZE)[whence]+n
        return self.offset

    def tell(self):
        return self.offset

    def read(self,n=-1):
        if self.offset<self.start:
            raise OSError('Directory view excludes member payloads')
        d=self.tail[self.offset-self.start:] if n<0 else self.tail[self.offset-self.start:self.offset-self.start+n]
        self.offset+=len(d)
        return d

    def seekable(self):
        return True


def fetch(member,out):
    name=PurePosixPath(member.filename).name
    dest=out/name
    if dest.exists() and (zlib.crc32(dest.read_bytes())&0xffffffff)==member.CRC:
        return
    assert member.compress_type==zipfile.ZIP_STORED
    start=member.header_offset
    stop=start+member.compress_size+4095
    part=out/(name+'.region')
    subprocess.run(['curl.exe','-fLsS','--connect-timeout','20','--max-time','110','-r',f'{start}-{stop}',
                    '-o',str(part),URL],check=True)
    with part.open('rb') as f:
        h=struct.unpack('<4s5H3I2H',f.read(30))
        assert h[0]==b'PK\x03\x04'
        assert f.read(h[-2]).decode('utf-8')==member.filename
        f.seek(h[-1],1)
        body=f.read(member.file_size)
        assert len(body)==member.file_size and (zlib.crc32(body)&0xffffffff)==member.CRC
    partial=dest.with_suffix('.partial')
    partial.write_bytes(body)
    partial.replace(dest)
    part.unlink()
    print(name,len(body),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--match',required=True)
    p.add_argument('--list',action='store_true')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(DirectoryView(a.directory)) as z:
        items=[i for i in z.infolist() if re.search(a.match,i.filename,re.I)]
    assert items
    if a.list:
        for item in items:
            print(item.filename,item.header_offset,item.file_size)
    else:
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda m:fetch(m,a.out),items))


if __name__=='__main__':
    main()
