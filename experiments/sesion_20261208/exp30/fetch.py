"""Retrieve only the named TIMS-Bench library members via validated HTTP ranges."""

import hashlib
import io
import json
from pathlib import Path
import re
import shutil
from time import sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile


URL = 'https://zenodo.org/records/20816379/files/data_clean_2026-06-23.zip?download=1'
SIZE = 9_122_277_960
MEMBERS = {'plant_spikein_lib.pq', 'reframe_spikein_lib.pq', 'reframe_ms2s_with_ccs.parquet',
           'reframe_smiles_list.csv', 'nist_srm_spikein_lib.pq'}
ROOT = Path(__file__).resolve().parent


class RemoteZip(io.RawIOBase):
    def __init__(self):
        self.position = 0
        self.start = -1
        self.buffer = b''
        self.downloaded = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, SIZE)[whence] + offset
        return self.position

    def read(self, size=-1):
        remaining = SIZE - self.position
        size = remaining if size < 0 else min(size, remaining)
        out = bytearray()
        while len(out) < size:
            if not self.start <= self.position < self.start + len(self.buffer):
                self.start = self.position
                stop = min(SIZE, self.start + max(65_536, min(size - len(out), 4_194_304))) - 1
                for attempt in range(4):
                    try:
                        request = Request(URL + f'&range={self.start}', headers={
                            'Range': f'bytes={self.start}-{stop}', 'Accept-Encoding': 'identity'})
                        with urlopen(request, timeout=30) as response:
                            match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                            if response.status != 206 or not match or int(match[1]) != self.start or int(match[3]) != SIZE:
                                raise OSError(f'Invalid range response ({response.status})')
                            self.buffer = response.read(int(match[2]) - self.start + 1)
                        if not self.buffer:
                            raise OSError('Empty range body')
                        self.downloaded += len(self.buffer)
                        break
                    except OSError as error:
                        if attempt == 3:
                            raise
                        sleep(min(45, int(error.headers.get('Retry-After', 4))) if isinstance(error, HTTPError) and error.code == 429 else 2 ** attempt)
            offset = self.position - self.start
            piece = self.buffer[offset:offset + size - len(out)]
            self.position += len(piece)
            out.extend(piece)
        return bytes(out)


def main():
    store = ROOT / 'data'
    store.mkdir(exist_ok=True)
    remote = RemoteZip()
    with ZipFile(remote) as archive:
        inventory = [{'member': row.filename, 'bytes': row.file_size, 'compressed_bytes': row.compress_size}
                     for row in archive.infolist() if 'library_spectra/' in row.filename]
        (store / 'inventory.json').write_text(json.dumps(inventory, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(inventory, indent=2), flush=True)
        for row in archive.infolist():
            name = Path(row.filename).name
            if name not in MEMBERS:
                continue
            destination = store / name
            if destination.is_file() and destination.stat().st_size == row.file_size:
                continue
            pending = destination.with_suffix(destination.suffix + '.part')
            with archive.open(row) as incoming, pending.open('wb') as outgoing:
                shutil.copyfileobj(incoming, outgoing, length=4_194_304)
            pending.replace(destination)
            print(f'{name}: {row.file_size} bytes; CRC validated; transferred {remote.downloaded}', flush=True)
    with (store / 'sha256.json').open('w', encoding='utf-8') as handle:
        json.dump({name: hashlib.sha256((store / name).read_bytes()).hexdigest() for name in sorted(MEMBERS)}, handle, indent=2)


if __name__ == '__main__':
    main()
