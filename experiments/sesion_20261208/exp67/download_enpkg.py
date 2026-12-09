"""Fetch only selected public ZIP members and verify their CRC and SHA-256."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfileobj
from zipfile import ZipFile

from inventory import HERE, save, SelectiveRange


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle,'sha256').hexdigest()


def get(wanted):
    manifest = json.loads((HERE/'enpkg_zip.json').read_bytes())
    selected = [x for x in manifest['members'] if Path(x['name']).name in wanted]
    assert len(selected) == len(wanted)
    assert sum(x['compressed'] for x in selected) < 65_000_000
    names = HERE/'files'
    names.mkdir(exist_ok=True)
    result = {}
    with SelectiveRange(manifest['link'],manifest['entire_bytes']) as remote, ZipFile(remote) as zipped:
        for item in selected:
            info = zipped.getinfo(item['name'])
            assert info.file_size == item['bytes'] and info.compress_size == item['compressed']
            assert f'{info.CRC:08x}' == item['crc']
            out = names / Path(info.filename).name
            temp = out.with_suffix('.part')
            if not out.exists():
                with zipped.open(info) as incoming,temp.open('wb') as target:
                    copyfileobj(incoming,target, length=2*1024**2)
                assert temp.stat().st_size == info.file_size
                temp.replace(out)
            assert out.stat().st_size == info.file_size
            result[out.name] = dict(item,sha256=digest(out))
            print(out.name,out.stat().st_size,result[out.name]['sha256'],flush=True)
    save('downloads_'+str(manifest['record'])+'.json',result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('members', nargs='+')
    get(parser.parse_args().members)
