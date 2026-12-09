"""Fetch only the pinned official Orbitrap and ICEBERG release artifacts."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

import requests


HERE = Path(__file__).resolve().parent
ASSETS = HERE/'weights'
SIMULATION = 'https://www.dropbox.com/scl/fo/mcj0ngdvuj2xkhr983frb/ABGLrS8ZCeyYUWhzRfxPtRg?dl=1&rlkey=rccvo52cehh75ma1yy8jji46t'
GLACIER = 'https://www.dropbox.com/scl/fo/r82eluc6qhm48h9b4xgze/AK_SVKXUOcJlGk8TnC6na9I?dl=1&rlkey=c4upk39c21h6go4rbzxfmd9jo'


def digest(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def download(url, name, limit, expected=None, size=None):
    ASSETS.mkdir(exist_ok=True)
    out = ASSETS/name
    if not out.exists():
        tmp = out.with_suffix('.part')
        response = requests.get(url,timeout=(12,35),stream=True)
        with response:
            response.raise_for_status()
            count = int(response.headers.get('Content-Length','0'))
            if count and (count>limit or size is not None and count!=size):
                raise ValueError(f'Unexpected transfer size {count}')
            transferred, h = 0, sha256()
            print(name,response.status_code,count,flush=True)
            with tmp.open('wb') as f:
                for block in response.iter_content(1024*1024):
                    transferred += len(block)
                    if transferred>limit:
                        raise ValueError('Transfer size limit exceeded')
                    h.update(block)
                    f.write(block)
            if size is not None and size!=transferred or expected is not None and h.hexdigest()!=expected:
                raise ValueError('Release checksum or byte count mismatch')
        with tmp.open('rb') as f:
            if f.read(4) != b'PK\x03\x04':
                raise ValueError('Expected ZIP archive')
        tmp.replace(out)
    assert expected is None or digest(out)==expected
    assert size is None or size==out.stat().st_size
    result = dict(url=url,name=name,bytes=out.stat().st_size,sha256=digest(out),expected_sha256=expected)
    (HERE/(out.stem+'_download.json')).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(result,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('asset',choices=['orbitrap','ice_simulation','glacier_simulation'])
    target = p.parse_args().asset
    if target=='orbitrap':
        release = json.loads((HERE/'mol_releases.json').read_bytes())
        row, = [x for r in release if r['tag_name']=='v1.4.0' for x in r['assets'] if x['name']=='molnet_orbitrap_v1.4.0.zip']
        download(row['browser_download_url'],row['name'],480_000_000,row['digest'].split(':')[1],row['size'])
    elif target=='ice_simulation':
        download(SIMULATION,'ice_msg_simulation.zip',140_000_000)
    else:
        download(GLACIER,'glacier_msg_simulation.zip',190_000_000)


if __name__ == '__main__':
    main()
