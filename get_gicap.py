"""Read the public GICAP ZIP directory and download only selected labeled CSV entries."""
import argparse
import io
from pathlib import Path, PurePosixPath
import shutil
import urllib.request
import zipfile

URL='https://ss3.scayle.es/riubu-1/GICAP/UBUGICAP_AI4SECIOT_v1-2026.zip'
SIZE=18126534532
ETAG='"900bd0488a062a70e2e8a4f17d019273-3458"'

class RemoteZIP(io.RawIOBase):
    def __init__(self):
        self.offset=0
        self.start=-1
        self.data=b''
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.offset
    def seek(self,offset,whence=0):
        self.offset=[0,self.offset,SIZE][whence]+offset
        if self.offset<0:raise IOError('negative seek')
        return self.offset
    def read(self,n=-1):
        n=min(n if n>=0 else SIZE-self.offset,SIZE-self.offset)
        if not n:return b''
        end=self.offset+n
        if not (self.start<=self.offset and end<=self.start+len(self.data)):
            limit=min(SIZE-1,self.offset+max(n,1<<20)-1)
            headers={'Range':f'bytes={self.offset}-{limit}','If-Match':ETAG}
            req=urllib.request.Request(URL,headers=headers)
            with urllib.request.urlopen(req,timeout=55) as r:
                if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {self.offset}-{limit}/{SIZE}':
                    raise IOError(f'Unexpected range response {r.status} {r.headers.get("Content-Range")}')
                self.data=r.read()
            self.start=self.offset
        chunk=self.data[self.offset-self.start:end-self.start]
        self.offset=end
        if len(chunk)!=n:raise IOError('truncated range')
        return chunk

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--extract',nargs='*',help='Exact basenames in 05_Labeled_Flows to download')
    p.add_argument('--dos',choices=['ICMP','SYN'],help='Download all labeled captures in the named DoS family')
    a=p.parse_args()
    with zipfile.ZipFile(RemoteZIP()) as z:
        files=[i for i in z.infolist() if '/05_Labeled_Flows/' in i.filename and i.filename.lower().endswith('.csv')]
        if not files:
            files=[i for i in z.infolist() if 'label' in i.filename.lower() and i.filename.lower().endswith('.csv')]
        if a.dos:
            files=[i for i in files if f'/DenialofService/{a.dos}_FLOOD/' in i.filename]
            a.extract=[PurePosixPath(i.filename).name for i in files]
        for i in files:print(i.filename,i.file_size,i.compress_size,flush=True)
        if a.extract:
            a.out.mkdir(exist_ok=True,parents=True)
            for name in a.extract:
                i,=[e for e in files if PurePosixPath(e.filename).name==name]
                target=a.out/name
                tmp=target.with_suffix('.partial')
                with z.open(i) as f,tmp.open('wb') as out:
                    shutil.copyfileobj(f,out,1<<20)
                tmp.replace(target)
                print('Downloaded',target,i.CRC,flush=True)
if __name__=='__main__':main()

