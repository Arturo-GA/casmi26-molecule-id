"""Inventory the official archive and retrieve a few small, CRC-checked members."""

import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'exp30'))
import fetch as range_fetch

range_fetch.URL = 'https://zenodo.org/api/records/804241/files/data.zip/content?download=1'
range_fetch.SIZE = 2_944_890_894

if __name__ == '__main__':
    remote = range_fetch.RemoteZip()
    destination = HERE / 'data'
    destination.mkdir(exist_ok=True)
    with ZipFile(remote) as archive:
        members = archive.infolist()
        inventory = [{'path': m.filename, 'bytes': m.file_size, 'compressed': m.compress_size,
                      'crc32': f'{m.CRC:08x}'} for m in members]
        (destination / 'inventory.json').write_text(json.dumps(inventory, indent=2) + '\n', encoding='utf-8')
        print(f'Central directory: {len(members)} members, {remote.downloaded} HTTP bytes', flush=True)
        for member in members:
            name = Path(member.filename).name
            if name not in {'spectra.txt', 'cv_ind.txt', 'ind_eval.txt', 'data_GNPS.mat'}:
                continue
            if member.file_size > 30_000_000:
                raise ValueError(f'Unexpected size for {member.filename}')
            data = archive.read(member)
            (destination / name).write_bytes(data)
            print(name, len(data), hashlib.sha256(data).hexdigest(), flush=True)
    print(f'Total downloaded {remote.downloaded} HTTP bytes', flush=True)
