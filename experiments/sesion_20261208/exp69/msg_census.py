"""Read only the adduct, energy and split columns of the official public parquet."""

from collections import Counter
from hashlib import sha256
import io
import json

import pyarrow.parquet as pq
import requests

from fetch_assets import HERE


class PublicRanges(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size = url, size
        self.session = requests.Session()
        self.pos = self.received = 0
        self.records = []

    def seek(self, offset, whence=0):
        self.pos = (0 if whence==0 else self.pos if whence==1 else self.size)+offset
        return self.pos

    def tell(self):
        return self.pos

    def readable(self):
        return True

    def seekable(self):
        return True

    def read(self, n=-1):
        n = min(self.size-self.pos, n if n>=0 else self.size)
        if not n:
            return b''
        if n<0 or self.pos<0 or self.received+n>14_000_000:
            raise ValueError('Invalid or oversized range')
        end = self.pos+n-1
        request = {'Range':f'bytes={self.pos}-{end}','Accept-Encoding':'identity'}
        response = self.session.get(self.url,headers=request,timeout=(10,20),stream=True)
        with response:
            if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {self.pos}-{end}/{self.size}':
                raise OSError(f'Unexpected range response {response.status_code} {response.headers.get("Content-Range")}')
            data = response.content
        assert len(data) == n
        self.records.append(dict(start=self.pos,end=end,sha256=sha256(data).hexdigest()))
        self.pos += n
        self.received += n
        return data

    def close(self):
        self.session.close()
        super().close()


def report(table):
    all_split, simulation, ce = Counter(),Counter(),Counter()
    ids=set()
    for row in table.to_pylist():
        ids.add(row['identifier'])
        key = (row['fold'],row['adduct'])
        all_split[key] += 1
        if row['collision_energy'] is not None:
            ce[key] += 1
            if row['simulation_challenge']:
                simulation[key] += 1
    def compact(rows):
        return {f'{split}|{adduct}':n for (split,adduct),n in sorted(rows.items())}
    assert len(ids)==len(table)
    return dict(rows=len(table),all=compact(all_split),known_ce=compact(ce),simulation=compact(simulation))


def main():
    spec, = json.loads((HERE/'msg_parquet.json').read_bytes())['parquet_files']
    with PublicRanges(spec['url'],spec['size']) as remote:
        file=pq.ParquetFile(remote)
        table=file.read(columns=['identifier','adduct','collision_energy','fold','simulation_challenge'],use_threads=False)
        meta=dict(spec=spec,ranges=remote.records,transferred=remote.received,**report(table))
    (HERE/'msg_census.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    print({k:v for k,v in meta.items() if k!='ranges'},flush=True)


if __name__=='__main__':
    main()
