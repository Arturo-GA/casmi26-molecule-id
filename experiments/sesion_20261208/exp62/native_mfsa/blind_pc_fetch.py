"""Retrieve original PubChem rows for every frozen blind MFSA mass window."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
from subprocess import CalledProcessError
import json

import numpy as np
import pandas as pd

from pubchem_window import HEAD_TAIL, HERE, MOUNT, ROOT, digest, interval, source


OUT = HERE / 'blind_pubchem'
CONTROL = ROOT / 'exp29/local_control'
CAT = ROOT / 'research_wide/catalogue_inputs'
PROTOCOL = HERE / 'BLIND_PUBCHEM_PROTOCOL.md'


def sha(path):
    with path.open('rb') as file:
        return file_digest(file, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def verified_masses(path, reference):
    assert path.stat().st_size == reference['bytes']
    with path.open('rb') as f:
        first = f.read(HEAD_TAIL)
        f.seek(-HEAD_TAIL, 2)
        assert digest(first + f.read()) == reference['sha256_head_tail']
    return np.load(path, mmap_mode='r')


def search(mass, target):
    tol = target * 1e-5
    return int(mass.searchsorted(target - tol, side='left')), int(mass.searchsorted(target + tol, side='right'))


def merge(windows):
    spans = []
    for start, stop, mid in sorted(windows):
        if spans and start <= spans[-1][1]:
            lo, hi, mids = spans[-1]
            spans[-1] = lo, max(hi, stop), mids + [(start, stop, mid)]
        else:
            spans.append((start, stop, [(start, stop, mid)]))
    return spans


def get(action, *args):
    for attempt in range(3):
        try:
            return action(*args)
        except CalledProcessError:
            if attempt == 2:
                raise


def run():
    OUT.mkdir(exist_ok=True)
    weights = CONTROL / 'full1_freeze.json'
    windows_path = CONTROL / 'windows.json'
    assert sha(windows_path) == read(weights)['artifacts'][windows_path.name]
    targets = {k: value['mass'] for k, value in read(windows_path).items()}
    assert len(targets) == 40
    mount = read(MOUNT)
    refs = {Path(row['path']).name: row for row in mount
            if '/casmi26-pubchem-popularity-prior/casmi26-pubchem-tier/' in row['path']}
    masses = verified_masses(CAT / 'casmi26-pubchem-tier/pc_mass.npy', refs['pc_mass.npy'])
    off_name, smi_name = 'pc_off.npy', 'pc_smiles.npy'
    receipts = []
    off_n, off_type, off_head = get(source, off_name, refs[off_name], receipts)
    smi_n, smi_type, smi_head = get(source, smi_name, refs[smi_name], receipts)
    assert off_n == len(masses) + 1 and off_type == np.dtype('<i8') and smi_type == np.dtype('uint8')
    windows = [(a, b, mid) for mid, target in sorted(targets.items()) for a, b in [search(masses, target)]]
    requests = merge(windows)
    print('Verified store endpoints, queries', len(windows), 'distinct range pairs', len(requests), flush=True)

    def fetch(span):
        low, high, queries = span
        batch = []
        data = get(interval, off_name, off_head + low * 8, off_head + (high + 1) * 8,
                   refs[off_name]['bytes'], batch)
        offsets = np.frombuffer(data, dtype=off_type)
        assert len(offsets) == high - low + 1 and np.all(np.diff(offsets) >= 0)
        assert offsets[0] >= 0 and offsets[-1] <= smi_n
        raw = get(interval, smi_name, smi_head + int(offsets[0]), smi_head + int(offsets[-1]),
                  refs[smi_name]['bytes'], batch)
        ptrs = offsets - offsets[0]
        decoded = [raw[a:b].decode('ascii') for a, b in zip(ptrs[:-1], ptrs[1:], strict=True)]
        rows = [(mid, 'core', i, float(masses[i]), decoded[i-low]) for a, b, mid in queries for i in range(a, b)]
        return rows, batch

    rows = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for index, (result, batch) in enumerate(pool.map(fetch, requests), 1):
            rows.extend(result)
            receipts.extend(batch)
            print(f'Recovered {index}/{len(requests)} spans', flush=True)

    supplementary = {}
    for tier in ('delta', 'growth'):
        path = CAT / f'{tier}_pubchem_tier.csv'
        ref, = [item for item in mount if item['path'].endswith('/' + path.name)]
        assert ref['full'] and sha(path) == ref['sha256']
        data = pd.read_csv(path, usecols=['mass', 'smiles'])
        aux = data.mass.to_numpy()
        assert np.all(aux[1:] >= aux[:-1])
        supplementary[tier] = sha(path)
        for mid, target in sorted(targets.items()):
            a, b = search(aux, target)
            rows.extend((mid, tier, i, float(aux[i]), data.smiles.iat[i]) for i in range(a, b))
    frame = pd.DataFrame(rows, columns=['molecule_id', 'source', 'source_row', 'catalogue_mass', 'smiles'])
    assert set(frame.molecule_id) == set(targets)
    path = OUT / 'catalogue.parquet'
    frame.sort_values(['molecule_id', 'source', 'source_row']).to_parquet(path, index=False)
    counts = frame.groupby('source').size().to_dict()
    save(OUT / 'catalogue_freeze.json',
         {'protocol_sha256': sha(PROTOCOL), 'blind_mass_sha256': sha(windows_path),
          'catalogue_sha256': sha(path), 'mount_receipt_sha256': sha(MOUNT),
          'queries': len(targets), 'source_counts': counts, 'supplementary_sha256': supplementary,
          'range_count': len(receipts), 'range_bytes': sum(row['bytes'] for row in receipts),
          'ranges': receipts})
    print('Frozen catalogue rows', counts, flush=True)


if __name__ == '__main__':
    run()
