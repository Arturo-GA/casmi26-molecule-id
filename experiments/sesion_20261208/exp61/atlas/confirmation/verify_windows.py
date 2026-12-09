"""Verify Exp62 Atlas transport, on-disk hashes, and blind coverage."""

import json
from collections import Counter
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ATLAS = HERE.parent
WORKSPACE = ATLAS.parents[1]
sys.path.insert(0, str(ATLAS))
from fetch_atlas import MIB, SIGNS, formula_hill, request_rows, sha, write_json


def read(path):
    return json.loads(path.read_bytes())


def complete_window(folder, pair):
    formula, sign = pair
    path = folder / f'{formula}_{sign}.receipt.json'
    if not path.is_file():
        return None
    receipt = read(path)
    assert (receipt['formula'], SIGNS[receipt['adduct']]) == pair
    if receipt['state'] == 'complete':
        for name, expected in receipt['files'].items():
            assert sha(folder / name) == expected, name
        assert receipt['summary']['spectra'] > 0
    return receipt


def main():
    source = WORKSPACE / 'exp62'
    freeze = read(source / 'freeze.json')
    request_file = source / 'requests.json'
    cohort_file = source / 'cohort.json'
    assert sha(request_file) == freeze['requests']
    assert sha(cohort_file) == freeze['cohort']
    expected = {(formula_hill(f)[0], SIGNS[adduct]) for f, adduct in request_rows(request_file)}
    batch_path = HERE / 'batch.json'
    batch = read(batch_path)
    actual = {(r['formula'], SIGNS[r['adduct']]): r['state'] for r in batch['requests']}
    assert set(actual) == expected
    assert batch['total_transferred_bytes'] <= 3072 * MIB
    sums = Counter()
    checks = 0
    failures = []
    for pair, state in actual.items():
        receipt = complete_window(HERE, pair)
        assert receipt and receipt['state'] == state
        if state == 'complete':
            assert receipt['http']['wire_bytes'] <= 600 * MIB
            assert receipt['summary']['decoded_bytes'] <= 600 * MIB
            checks += len(receipt['files'])
            for name in ('spectra', 'peaks', 'unique_smiles', 'missing_cid'):
                sums[name] += receipt['summary'].get(name, 0)
        else:
            failures.append({'formula': pair[0], 'sign': pair[1], 'state': state,
                             'error': receipt.get('error'), 'errors': receipt['errors']})
    windows = dict(actual)
    coverage = {}
    for panel, rows in read(cohort_file).items():
        tally = Counter()
        for row in rows.values():
            pair = formula_hill(row['formula'])[0], row['sign']
            if pair not in windows:
                previous = [complete_window(ATLAS / folder, pair) for folder in ('cache', 'extension')]
                assert any(r and r['state'] == 'complete' for r in previous), pair
                windows[pair] = 'reused'
            tally[windows[pair]] += 1
        coverage[panel] = dict(tally)
    output = {'requests_sha256': freeze['requests'], 'cohort_sha256': freeze['cohort'],
              'batch_sha256': sha(batch_path), 'new_windows': dict(Counter(actual.values())),
              'verified_new_file_hashes': checks, 'coverage': coverage, 'new_window_counts': dict(sums),
              'total_transferred_bytes': batch['total_transferred_bytes'], 'unavailable_windows': failures}
    write_json(HERE / 'verification.json', output)
    print(json.dumps(output))


if __name__ == '__main__':
    main()
