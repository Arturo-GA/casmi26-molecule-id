"""Prepare, predict and score the sealed sodium-positive subset with native ICEBERG."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pyarrow.parquet as pq

from census import HERE, ROOT, digest, read, write
from score_losses import RECEIPT, RESULT, patched, unique_winner


PACKAGE = ROOT/'exp01/competition_candidate/audit'
RUNTIME = ROOT/'exp09/runtime'
NATIVE = HERE/'native_ice'
SIMULATOR = HERE/'simulate_sodium.py'
POLICY = HERE/'NATIVE_ICE.md'
SETUP = NATIVE/'setup.json'
SCANS = HERE/'blind/selected_vouchers.parquet'
ENERGY = {15.: 0, 17.5: 1}
LIMIT = 64


def software():
    original = read(ROOT/'exp19/run/inference_freeze.json')['files']
    files = [PACKAGE/'ice_runner.py', PACKAGE/'ckpt/gen.pt', PACKAGE/'ckpt/inten.pt',
             RUNTIME/'simulate.py', RUNTIME/'run.py', RUNTIME/'sim_core.py']
    expected = {p.relative_to(ROOT).as_posix(): digest(p) for p in files}
    if any(original[name] != value for name, value in expected.items()):
        raise ValueError('Published model weights or spectrum similarity code changed')
    return dict(published=expected, simulator=digest(SIMULATOR), local_score=digest(Path(__file__)),
                rule=digest(POLICY), scans=digest(SCANS), original_blind_scores=digest(RESULT))


def setup():
    if digest(RESULT) != read(RECEIPT)['scores_sha256']:
        raise ValueError('Seal the primary blind score first')
    software_hashes = software()
    eligible = read(RESULT)['eligible']
    queries = {}
    for mid, data in eligible.items():
        candidates = {key: row[0] for key, row in data['candidates'].items() if row[4] > 0}
        if candidates and not data['failed_paths']:
            queries[mid] = candidates
    sizes = {mid: len(candidates) for mid, candidates in queries.items()}
    unique = sorted({s for candidates in queries.values() for s in candidates.values()})
    NATIVE.mkdir(exist_ok=True)
    batches = {}
    for start in range(0, len(unique), LIMIT):
        path = NATIVE/f'input_{start//LIMIT:03d}.json'
        batch = unique[start:start+LIMIT]
        write(path, batch)
        batches[path.name] = dict(count=len(batch), sha256=digest(path))
    info = dict(input_hashes=software_hashes, queries=queries, sizes=sizes, batches=batches, unique=len(unique))
    write(SETUP, info)
    print(dict(sizes=sizes, unique=len(unique), batch_sizes=[b['count'] for b in batches.values()]), flush=True)


def stable_setup():
    spec = read(SETUP)
    if spec['input_hashes'] != software():
        raise ValueError('Frozen sodium ICEBERG setup changed')
    return spec


def run(device, pilot):
    spec = stable_setup()
    batches = list(spec['batches'].items())
    for name, batch in batches[:1] if pilot else batches:
        source = NATIVE/name
        destination = NATIVE/name.replace('input_', 'model_')
        stamp = destination.with_suffix('.receipt.json')
        if digest(source) != batch['sha256']:
            raise ValueError(f'Frozen batch changed for {name}')
        if stamp.exists():
            if read(stamp) != dict(input=digest(source), output=digest(destination)):
                raise ValueError(f'Frozen ICEBERG output changed for {name}')
            continue
        temporary = destination.with_suffix('.partial.json')
        print('Starting', name, batch['count'], flush=True)
        with destination.with_suffix('.log').open('wb') as log:
            subprocess.run([sys.executable, '-B', str(SIMULATOR), str(PACKAGE), str(source), str(temporary),
                            str(PACKAGE/'site'), device, '900'], check=True, stdout=log, stderr=subprocess.STDOUT)
        profiles = read(temporary)
        if set(profiles) != set(read(source)):
            raise ValueError(f'ICEBERG changed the set of candidates in {name}')
        temporary.replace(destination)
        write(stamp, dict(input=digest(source), output=digest(destination)))


def row_similarity(scan, profile, merge, prepare, compare, cutoff_reference):
    precursor = scan['precursor_mz']
    energy = float(scan['collision_energy_orig'].split()[1])
    if scan['collision_energy_orig_units'] != 'electronvolt' or energy not in ENERGY:
        raise ValueError('Expected the frozen original collision energies in electronvolts')
    # This preserves the inherited binning function's cutoff at measured m/z minus 1.5 Da.
    mz, weight = merge([profile[ENERGY[energy]]], precursor - cutoff_reference)
    m, v = prepare(precursor, scan['ms2_mzs'], scan['ms2_normalized_intensities'])
    return compare(np.array([0]), np.array([0, len(mz)]), mz, weight, m, v, precursor - 1.5)[0]


def score():
    cache = NATIVE/'numba_cache'
    cache.mkdir(exist_ok=True)
    os.environ.setdefault('NUMBA_CACHE_DIR', str(cache))
    sys.path.insert(0, str(RUNTIME))
    from run import PROTON, merge_profiles
    from sim_core import compare_rows, prepare_scan

    spec = stable_setup()
    profiles = {}
    model_hashes = {}
    for name, batch in spec['batches'].items():
        data = NATIVE/name.replace('input_', 'model_')
        model_hashes[name] = digest(data)
        if read(data.with_suffix('.receipt.json')) != dict(input=batch['sha256'], output=model_hashes[name]):
            raise ValueError(f'Frozen batch receipt does not match {name}')
        profiles.update(read(data))
    observed = pq.read_table(SCANS).to_pylist()
    base = read(RESULT)['full1']
    rankings = {}
    for mid, candidates in spec['queries'].items():
        incomplete = sorted(key for key, s in candidates.items() if profiles.get(s) is None or
                            any(not sub[0] for sub in profiles[s]))
        result = dict(size=len(candidates), incomplete=incomplete, full1_after=base[mid], scores={}, winner=None)
        rankings[mid] = result
        if incomplete:
            continue
        scans = [scan for scan in observed if mid == scan['molecule_id']]
        scores = {key: [float(np.mean([row_similarity(scan, profiles[s], merge_profiles, prepare_scan, compare_rows, PROTON)
                                      for scan in scans]))] for key, s in candidates.items()}
        best = unique_winner(scores, 0)
        result.update(scores=scores, winner=best, full1_after=patched(base[mid], best))
    blind_output = NATIVE/'blind_rankings.json'
    write(blind_output, rankings)
    write(NATIVE/'score_receipt.json', dict(setup_sha256=digest(SETUP), model_sha256=model_hashes,
                                           ranks_sha256=digest(blind_output)))


def evaluate():
    from census import EXP29
    from evaluate_losses import effects, rank, span

    receipt = read(NATIVE/'score_receipt.json')
    path = NATIVE/'blind_rankings.json'
    if digest(path) != receipt['ranks_sha256'] or digest(SETUP) != receipt['setup_sha256']:
        raise ValueError('Sodium ICEBERG scores are unsealed')
    truth_path = EXP29/'labels.json'
    if digest(truth_path) != read(EXP29/'cohort_manifest.json')['labels_sha256']:
        raise ValueError('MFSA labels changed')
    truth = {r['molecule_id']: r['truth_metric_key'] for r in read(truth_path)}
    base = read(RESULT)['full1']
    queries = read(path)
    rows = {}
    for mid, key in truth.items():
        before = rank(base[mid], key)
        if mid not in queries:
            rows[mid] = dict(before=before, after=before)
            continue
        query = queries[mid]
        scores = query['scores']
        winner = query['winner']
        rows[mid] = dict(before=before, after=rank(query['full1_after'], key), total=query['size'],
                         incomplete=len(query['incomplete']), winner_correct=bool(winner and winner['key'] == key),
                         emitted=bool(winner and winner['key']), true_ice=span(scores, key, 0))
    total = dict(all_panel=effects(rows), model_panel=effects({mid: rows[mid] for mid in queries}),
                 incomplete=sum(bool(rows[mid]['incomplete']) for mid in queries),
                 compared=sum(rows[mid]['total'] > 1 and not rows[mid]['incomplete'] for mid in queries),
                 emitted=sum(rows[mid]['emitted'] for mid in queries), correct=sum(rows[mid]['winner_correct'] for mid in queries))
    write(NATIVE/'results.json', dict(total=total, rows=rows, score_receipt_sha256=digest(NATIVE/'score_receipt.json'),
                                     labels_sha256=digest(truth_path)))
    print(total, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('setup', 'run', 'score', 'evaluate'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    {'setup': setup, 'run': lambda: run(args.device, args.pilot), 'score': score, 'evaluate': evaluate}[args.stage]()
