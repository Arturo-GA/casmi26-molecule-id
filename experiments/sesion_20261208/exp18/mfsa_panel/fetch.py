"""Recover just the three source mzML members by byte range and verify CRC."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from shutil import copyfileobj
import sys
from zipfile import ZipFile
from zlib import crc32

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'research_wide'))
from verify_standard_ms2 import SelectiveRange

SUPPORT = ROOT / 'research_wide/standards_sources'
RAW = HERE / 'private_sources'
IDS = {'DA02', 'DA05', 'DA14'}


def crc(path):
    value = 0
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value = crc32(block, value)
    return f'{value:08x}'


def fetch(sample, member, source, verify):
    destination = RAW / f'{sample}.mzML'
    if destination.exists():
        if crc(destination) != verify:
            raise ValueError(f'Existing member failed CRC: {sample}')
        return
    stage = destination.with_suffix('.tmp')
    for attempt in range(3):
        try:
            with SelectiveRange(source['links']['self'], source['size']) as remote, ZipFile(remote) as archive:
                info = archive.getinfo(member)
                assert f'{info.CRC:08x}' == verify
                print(sample, info.compress_size, flush=True)
                with archive.open(member) as input_stream, stage.open('wb') as output:
                    copyfileobj(input_stream, output, length=1024 * 1024)
            if crc(stage) != verify:
                raise ValueError(f'Downloaded member failed CRC: {sample}')
            stage.replace(destination)
            break
        except OSError:
            if attempt == 2:
                raise


if __name__ == '__main__':
    RAW.mkdir(exist_ok=True)
    index_path, = SUPPORT.glob('zip_index_15503081_daphnane*.json')
    index = json.loads(index_path.read_bytes())
    checks = {r['sample_id']: r['archive_crc32'] for r in json.loads((SUPPORT/'mfsa_selected_ms2.json').read_bytes())}
    members = {Path(r['name']).name.split('_', 1)[0]: r for r in index['members']
               if r['name'].lower().endswith('.mzml') and Path(r['name']).name.split('_', 1)[0] in IDS}
    assert set(members) == IDS and set(checks) == IDS
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = [pool.submit(fetch, sample, member['name'], index['source'], checks[sample])
                   for sample, member in members.items()]
        for job in pending:
            job.result()
