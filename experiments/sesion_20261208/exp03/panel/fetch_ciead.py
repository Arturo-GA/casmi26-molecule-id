"""Inspect the university-hosted ZIP64 over HTTP ranges; extract selected data members only."""
import argparse
from hashlib import file_digest
import io
from pathlib import Path
import shutil
from zipfile import ZipFile

import requests

URL = "https://www.moleculardetective.org/CIeaD_library.zip"
OUT = Path(__file__).resolve().parent / "raw" / "ciead"


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.client = requests.Session()
        self.client.headers["Accept-Encoding"] = "identity"
        head = self.client.head(url,timeout=30)
        head.raise_for_status()
        self.length = int(head.headers["Content-Length"])
        self.at = 0
        self.start, self.buffer = 0,b""

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = offset if whence==0 else (self.at if whence==1 else self.length)+offset
        return self.at

    def read(self, size=-1):
        if self.at < 0:
            raise IOError("Negative range")
        if size < 0:
            size = self.length-self.at
        size = min(size,self.length-self.at)
        if size <= 0:
            return b""
        if self.at<self.start or self.at+size>self.start+len(self.buffer):
            end = min(self.length, self.at+max(size, 4*1024**2))-1
            with self.client.get(self.url,headers={"Range":f"bytes={self.at}-{end}"},timeout=(20,90),stream=True) as resp:
                if resp.status_code!=206 or resp.headers.get("Content-Range")!=f"bytes {self.at}-{end}/{self.length}":
                    raise IOError(f"Unexpected byte range {resp.status_code} {resp.headers.get('Content-Range')}")
                self.buffer = resp.content
            self.start = self.at
            if len(self.buffer)!=end+1-self.start:
                raise IOError("Truncated range")
        off = self.at-self.start
        self.at += size
        return self.buffer[off:off+size]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("member",nargs="*")
    args=p.parse_args()
    with ZipFile(RangeFile(URL)) as z:
        if not args.member:
            for i in z.infolist():
                print(i.filename,i.file_size,i.compress_size)
            return
        OUT.mkdir(exist_ok=True)
        for member in args.member:
            i = z.getinfo(member)
            target = OUT / Path(i.filename).name
            temp = target.with_suffix(target.suffix+".part")
            with z.open(i) as src,temp.open("wb") as dst:
                shutil.copyfileobj(src,dst,1024**2)
            if temp.stat().st_size!=i.file_size:
                raise IOError("Truncated archive member")
            temp.replace(target)
            with target.open("rb") as f:
                print(target.name,target.stat().st_size,file_digest(f,"sha256").hexdigest())


if __name__=="__main__":
    main()
