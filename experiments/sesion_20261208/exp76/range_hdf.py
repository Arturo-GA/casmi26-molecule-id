"""Read selected public MAGMa HDF5 records without downloading the complete shards."""

import argparse
from functools import lru_cache
from hashlib import sha256
import io
import json
from math import isfinite
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'exp11/site'))
import h5py
import numpy as np
import requests


SHARDS = {1: 'casmi26-magma-part-1', 2: 'casmi26-magma-part-2', 3: 'casmi26-magma-part-3-full'}
BLOCK = 128 * 1024
FILE = 'magma_tree_with_inten.hdf5'
BASE = 'https://www.kaggle.com/api/v1/datasets/download/barnobarno'


def save(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read(path):
    return json.loads(path.read_bytes())


class RangeFile(io.RawIOBase):
    def __init__(self, part, cap):
        self.source = f'{BASE}/{SHARDS[part]}/{FILE}'
        raw = subprocess.run(['curl.exe', '-fsSL', '--range', '0-0', '--max-filesize', '1', '--max-time', '25',
                              '-o', 'NUL', '-w', '%{url_effective}', self.source], capture_output=True, check=True)
        self._signed = raw.stdout.decode('utf-8')
        host = urlsplit(self._signed).hostname or ''
        assert host.endswith('.googleapis.com') or host.endswith('.kaggleusercontent.com')
        entry, = [r for r in read(HERE / f'{SHARDS[part]}.files.json') if r['name'] == FILE]
        self.size = int(entry['size'])
        self.session = requests.Session()
        self.transferred = 1
        self.cap = cap
        self.pos = 0
        self.ranges = []

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        if self.pos < 0:
            raise OSError('Negative HDF5 offset')
        return self.pos

    @lru_cache(maxsize=768)
    def block(self, number):
        start = number * BLOCK
        stop = min(self.size, start + BLOCK)
        if start >= stop or self.transferred + stop - start > self.cap:
            raise OSError('HDF5 range budget exhausted')
        headers = {'Range': f'bytes={start}-{stop-1}', 'Accept-Encoding': 'identity'}
        with self.session.get(self._signed, headers=headers, stream=True, timeout=(10, 20)) as response:
            expected = f'bytes {start}-{stop-1}/{self.size}'
            if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                raise OSError(f'Invalid public range {response.status_code} for {expected}')
            data = response.raw.read(stop - start + 1)
        assert len(data) == stop - start
        self.transferred += len(data)
        self.ranges.append({'start': start, 'stop': stop, 'sha256': sha256(data).hexdigest()})
        return data

    def readinto(self, buffer):
        count = 0
        length = min(len(buffer), max(0, self.size - self.pos))
        while count < length:
            page = self.block(self.pos // BLOCK)
            start = self.pos % BLOCK
            fragment = page[start:start + length - count]
            size = len(fragment)
            buffer[count:count + size] = fragment
            self.pos += size
            count += size
        return count

    def close(self):
        self.block.cache_clear()
        self.session.close()
        super().close()


def plain(value):
    if isinstance(value, (bytes, np.bytes_)):
        line = bytes(value).decode('utf-8')
        return json.loads(line, parse_constant=lambda _: None) if line.startswith(('{', '[')) else line
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float):
        return value if isfinite(value) else None
    if isinstance(value, list):
        return [plain(x) for x in value]
    return value


def fetch_object(node, depth=0):
    if depth > 6:
        raise ValueError('Unexpected nested HDF5 record')
    if isinstance(node, h5py.Dataset):
        if node.size > 200_000:
            raise ValueError(f'Unexpected trace dataset {node.name} has {node.size} entries')
        return plain(node[()])
    return {'attributes': {key: plain(value) for key, value in node.attrs.items()},
            **{key: fetch_object(child, depth+1) for key, child in node.items()}}


def get_sample(file, row):
    energies = json.loads(row['collision_energy_ev'])
    energy = ('nan' if not energies else f'{float(energies[len(energies)//2]):g}')
    name = f"{row['spec']}_collision {energy}"
    for key in (name, name + '.json'):
        if key in file:
            return key, fetch_object(file[key])
    return None, None


def run(part, cap, ions):
    requested = [r for r in read(HERE / 'sample_requests.json')
                 if r['part'] == part and (not ions or r['ionization'] in ions)]
    samples = []
    with RangeFile(part, cap) as remote:
        print(part, 'public byte range available', remote.size, flush=True)
        with h5py.File(remote, 'r') as file:
            print(part, 'HDF5 header parsed', remote.transferred, flush=True)
            for row in requested:
                key, object_ = get_sample(file, row)
                samples.append({**row, 'hdf5_key': key, 'record': object_})
                print(part, row['spec'], row['ionization'], bool(key), remote.transferred, flush=True)
                save(HERE / f'hdf5_samples_part{part}.json', {'source': remote.source, 'wire_bytes': remote.transferred,
                                                             'file_bytes': remote.size, 'ranges': remote.ranges,
                                                             'samples': samples})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('part', type=int, choices=SHARDS)
    p.add_argument('--cap-mib', type=int, default=64)
    p.add_argument('--ion', action='append', default=[])
    args = p.parse_args()
    run(args.part, args.cap_mib * 1024 * 1024, args.ion)
