"""Recover the actual frozen .531 PubChem input window by verified byte ranges."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'exp03'))
from evaluate_rescues import key


BASE = ('https://www.kaggle.com/api/v1/datasets/download/'
        'dmitriigluzdov/casmi26-pubchem-popularity-prior/')
MOUNT = ROOT / 'exp07/base531/results/v43_mounted_input_hashes.json'
HEAD_TAIL = 4 * 1024 * 1024
MAX_SLICE = 16 * 1024 * 1024


def digest(content):
    return sha256(content).hexdigest()


def interval(filename, start, stop, count, receipts):
    size = stop - start
    assert 0 < size <= MAX_SLICE
    end = stop - 1
    url = BASE + quote('casmi26-pubchem-tier/' + filename, safe='')
    with TemporaryDirectory(dir=HERE, prefix='pc-slice-') as directory:
        path = Path(directory) / 'range.bin'
        probe = subprocess.run(['curl.exe', '-fsSL', '--connect-timeout', '12', '--max-time', '45',
                                '--range', f'{start}-{end}', '--max-filesize', str(size), '-D', '-',
                                '-o', str(path), url], capture_output=True, check=True)
        observed = re.findall(rb'^Content-Range:\s*(\S+ \S+)\r?$', probe.stdout, re.I | re.M)
        expected = f'bytes {start}-{end}/{count}'
        assert observed and observed[-1].decode('ascii') == expected, observed
        content = path.read_bytes()
        assert len(content) == size
    receipts.append({'source': url, 'content_range': expected, 'sha256': digest(content), 'bytes': size})
    return content


def source(filename, reference, receipts):
    total = reference['bytes']
    start = interval(filename, 0, HEAD_TAIL, total, receipts)
    end = interval(filename, total - HEAD_TAIL, total, total, receipts)
    signature = digest(start + end)
    assert signature == reference['sha256_head_tail'], filename
    binary = BytesIO(start)
    assert np.lib.format.read_magic(binary) == (1, 0)
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(binary)
    assert not fortran and len(shape) == 1 and binary.tell() + shape[0] * dtype.itemsize == total
    return shape[0], dtype, binary.tell()


def run():
    retrospective = json.loads((HERE / 'counterfactual.json').read_bytes())
    mid, truth = retrospective['id'], retrospective['truth']
    target = retrospective['catalogue_census']['target']
    manifest = {Path(item['path']).name: item for item in json.loads(MOUNT.read_bytes())
                if '/casmi26-pubchem-popularity-prior/casmi26-pubchem-tier/' in item['path']}
    mass_path = ROOT / 'research_wide/catalogue_inputs/casmi26-pubchem-tier/pc_mass.npy'
    mass_reference = manifest['pc_mass.npy']
    assert mass_path.stat().st_size == mass_reference['bytes']
    with mass_path.open('rb') as f:
        first = f.read(HEAD_TAIL)
        f.seek(-HEAD_TAIL, 2)
        assert digest(first + f.read()) == mass_reference['sha256_head_tail']
    masses = np.load(mass_path, mmap_mode='r')
    tol = target * 1e-5
    low = int(masses.searchsorted(target - tol, side='left'))
    high = int(masses.searchsorted(target + tol, side='right'))
    receipts = []
    off, smiles = ('pc_off.npy', 'pc_smiles.npy')
    n, dtype, prefix = source(off, manifest[off], receipts)
    assert n == len(masses) + 1 and dtype == np.dtype('<i8')
    offset = interval(off, prefix + low * 8, prefix + (high + 1) * 8,
                      manifest[off]['bytes'], receipts)
    offsets = np.frombuffer(offset, dtype=dtype)
    assert len(offsets) == high - low + 1 and np.all(np.diff(offsets) >= 0)
    n, dtype, prefix = source(smiles, manifest[smiles], receipts)
    assert dtype == np.dtype('uint8') and offsets[0] >= 0 and offsets[-1] <= n
    raw = interval(smiles, prefix + int(offsets[0]), prefix + int(offsets[-1]),
                   manifest[smiles]['bytes'], receipts)
    relative = offsets - offsets[0]
    candidates = [raw[a:b].decode('ascii') for a, b in zip(relative[:-1], relative[1:], strict=True)]
    table = pd.DataFrame({'row': np.arange(low, high), 'smiles': candidates, 'mass': masses[low:high]})
    table['ppm'] = (table.mass / target - 1) * 1e6
    table['official_key'] = [key(s) for s in candidates]
    path = HERE / 'pubchem_window.csv'
    table.to_csv(path, index=False)
    matching = table[table.official_key.eq(truth)].to_dict(orient='records')
    result = {'scope': 'post-hoc public mounted store verification through the mass window; final .531 rank unknown',
              'query': mid, 'target_mass': target, 'truth_key': truth, 'rows': len(table),
              'first_row_inclusive': low, 'last_row_exclusive': high, 'matches': matching,
              'rows_smiles_sha256': digest(path.read_bytes()), 'range_receipts': receipts,
              'mount_inventory_sha256': digest(MOUNT.read_bytes())}
    (HERE / 'pubchem_window_receipt.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf8')
    print('PubChem rows:', len(table), 'direct official matches:', len(matching), 'match rows:', [r['row'] for r in matching])


if __name__ == '__main__':
    run()
