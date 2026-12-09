"""Freeze candidate connectivity ranks from measured MFSA sodium loss spectra."""

from bisect import bisect_left
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import csv
import importlib.util
from pathlib import Path
from statistics import median
import sys

import pyarrow.parquet as pq
from rdkit import RDLogger

from census import EXP29, HERE, ROOT, digest, read, write


EXP38 = ROOT / 'exp38'
POLICY = HERE / 'SCORING.md'
RESULT = HERE / 'losses_blind.json'
RECEIPT = HERE / 'losses_freeze.json'
NA = 22.989218


def exp38_module():
    sys.path.insert(0, str(EXP38))
    name = 'mfsa_exp38_census'
    try:
        spec = importlib.util.spec_from_file_location(name, EXP38 / 'census.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(EXP38))
    return module


def read_scans(path):
    groups = defaultdict(list)
    for scan in pq.read_table(path).to_pylist():
        precursor = scan['precursor_mz']
        if scan['adduct'] != '[M+Na]+':
            raise ValueError('Expected a measured sodium adduct')
        peaks = sorted((precursor - mz, intensity) for mz, intensity in zip(
            scan['ms2_mzs'], scan['ms2_normalized_intensities'], strict=True
        ) if intensity >= .01 and mz < precursor - 1.5)
        losses, intensities = zip(*peaks, strict=True) if peaks else ((), ())
        groups[scan['molecule_id']].append((precursor, losses, intensities))
    return dict(groups)


def intensity(scan, acid):
    _, losses, intensities = scan
    left = bisect_left(losses, acid - .01)
    right = bisect_left(losses, acid + .01, lo=left)
    if right < len(losses) and losses[right] == acid + .01:
        right += 1
    return max(intensities[left:right], default=0.)


def match(precursor, mass):
    return abs(precursor / (mass + NA) - 1) <= 1e-5


def read_inputs(exp):
    manifest = read(HERE / 'blind/manifest.json')
    old = read(EXP38 / 'freeze.json')
    full = read(EXP29 / 'local_control/full1_freeze.json')
    paths = dict(
        sodium=HERE/'blind/selected_vouchers.parquet',
        proposals=EXP38/'mfsa_blind.jsonl', parts=EXP38/'parts.json',
        catalogue=exp.CATALOGUE, full1=EXP29/'local_control/full1_pool_top25.csv',
        full1_ranked=EXP29/'local_control/full1_pool_ranked.parquet',
    )
    expected = dict(
        sodium=manifest['experiment_outputs']['selected_vouchers']['sha256'],
        proposals=old['panels']['mfsa']['proposals_sha'], parts=old['parts_sha'],
        catalogue=old['source_sha'], full1=full['artifacts']['full1_pool_top25.csv'],
        full1_ranked=full['artifacts']['full1_pool_ranked.parquet'],
    )
    hashes = {key: digest(path) for key, path in paths.items()}
    if hashes != expected:
        raise ValueError(f'Frozen input changed: {sorted(key for key in paths if hashes[key] != expected[key])}')
    hashes.update(protocol=digest(POLICY), script=digest(Path(__file__)), exp38_generator=digest(EXP38/'census.py'),
                  exp38_chemistry=digest(EXP38/'chemistry.py'), metric_key=digest(ROOT/'exp09/runtime/metric_key.py'))
    if hashes['exp38_generator'] != old['generator'] or hashes['exp38_chemistry'] != old['chemistry']:
        raise ValueError('Frozen Exp38 chemistry changed')
    return paths, hashes


def score_query(exp, paths, parts, known, own, donor_scores):
    candidates = {}
    failures = 0
    excluded = 0
    for left, right, prior, _ in paths:
        core, acyl = parts['cores'][left], parts['acyls'][right]
        mass = core['mass'] + acyl['mass']
        product = exp.product(core['smiles'], acyl['smiles'])
        if not product or abs(product[2] - mass) >= 1e-6:
            failures += 1
            continue
        key, smiles, _ = product
        if key in known:
            excluded += 1
            continue
        acid = acyl['mass'] + exp.OH
        eligible = [scan for scan in own if match(scan[0], mass)]
        measured = max((intensity(scan, acid) for scan in eligible), default=0.)
        donors = donor_scores[right] if eligible else [0.] * len(donor_scores[right])
        current = candidates.get(key)
        if current is None:
            candidates[key] = [smiles, acyl['supports'], prior, bool(eligible), measured, donors.copy()]
        else:
            current[1:5] = [max(a, b) for a, b in zip(
                current[1:5], (acyl['supports'], prior, bool(eligible), measured), strict=True)]
            current[5] = [max(a, b) for a, b in zip(current[5], donors, strict=True)]
    return candidates, failures, excluded


def unique_winner(candidates, field, position=None):
    values = [(row[field] if position is None else row[field][position], key) for key, row in candidates.items()]
    highest = max((value for value, _ in values), default=0.)
    winners = [key for score, key in values if score == highest] if highest > 0 else []
    return dict(key=winners[0] if len(winners) == 1 else None, ties=len(winners), score=highest)


def patched(base, winner):
    key = winner['key']
    return base if not key or key in base else base[:24] + [key]


def worker_start(parts_file, catalogue):
    global WORKER_EXP38, WORKER_PARTS, WORKER_KEYS
    RDLogger.DisableLog('rdApp.*')
    WORKER_EXP38 = exp38_module()
    WORKER_PARTS = read(parts_file)
    WORKER_KEYS = set(pq.read_table(catalogue, columns=['scorer_key'])['scorer_key'].to_pylist())


def run_one(ways, own, donor_scans):
    donor_scores = {}
    for right in {row[1] for row in ways}:
        acid = WORKER_PARTS['acyls'][right]['mass'] + WORKER_EXP38.OH
        donor_scores[right] = [max(intensity(scan, acid) for scan in scans) for scans in donor_scans]
    return score_query(WORKER_EXP38, ways, WORKER_PARTS, WORKER_KEYS, own, donor_scores)


def main():
    import json

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers', type=int, default=6)
    args = cli.parse_args()
    RDLogger.DisableLog('rdApp.*')
    exp = exp38_module()
    paths, hashes = read_inputs(exp)
    queries = read_scans(paths['sodium'])
    # A common donor pool preserves eligibility-independent donor availability.
    masses = {mid: median(scan[0] for scan in scans) for mid, scans in queries.items()}
    order = sorted(queries, key=lambda mid: (masses[mid], mid))
    proposals = {line['molecule_id']: line for line in map(json.loads, paths['proposals'].read_bytes().splitlines())}
    columns = ['query_raw_key', 'source_smiles', 'metric_key', 'rank']
    entries = pq.read_table(paths['full1_ranked'], columns=columns).to_pylist()
    key_by_source = {(row['query_raw_key'], row['source_smiles']): row['metric_key'] for row in entries if row['rank'] <= 25}
    with paths['full1'].open(encoding='utf8', newline='') as handle:
        base = {row['molecule_id']: [key_by_source[row['molecule_id'], s] for s in row['smiles'].split(';') if s]
                for row in csv.DictReader(handle)}
    if set(base) != set(proposals) or not set(queries) <= set(base):
        raise ValueError('Frozen molecules differ')
    results = {}
    stamps = HERE/'losses_by_query'
    stamps.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_start,
                             initargs=(paths['parts'], paths['catalogue'])) as pool:
        jobs = {}
        for i, mid in enumerate(order):
            query = proposals[mid]
            if query['diagnostic']['truncated']:
                continue
            stamp = stamps/f'{mid}.json'
            if stamp.is_file():
                cached = read(stamp)
                if cached['inputs'] != hashes:
                    raise ValueError(f'Inputs changed for frozen query {mid}')
                results[mid] = cached['scores']
                continue
            ways = query['paths']
            donors = order[i+1:] + order[:i]
            job = pool.submit(run_one, ways, queries[mid], [queries[donor] for donor in donors])
            jobs[job] = (mid, donors, len(ways), stamp)
        print('Scoring', len(jobs), 'complete Exp38 windows', flush=True)
        for job in as_completed(jobs):
            mid, donors, source_paths, stamp = jobs[job]
            candidates, failed, excluded = job.result()
            closest = min(donors, key=lambda other: (abs(masses[other] - masses[mid]), other))
            distance = abs(masses[closest] - masses[mid])
            winner = unique_winner(candidates, 4) if not failed else dict(key=None, ties=0, score=0.)
            controls = [unique_winner(candidates, 5, j) for j in range(len(donors))] if not failed else []
            results[mid] = dict(candidates=candidates, paths=source_paths, failed_paths=failed, known_paths=excluded,
                                spectrum_count=len(queries[mid]), sodium=winner, donor_winners=controls,
                                nearest_donor=donors.index(closest) if distance <= 20 else None,
                                nearest_donor_distance=distance, full1_after=patched(base[mid], winner))
            temporary = stamp.with_suffix('.partial.json')
            write(temporary, dict(inputs=hashes, scores=results[mid]))
            temporary.replace(stamp)
            print(mid, len(candidates), failed, winner, flush=True)
    write(RESULT, dict(field_order=['smiles', 'supports', 'exp38_h', 'sodium_mass', 'sodium', 'donors'],
                       donor_order=order, full1=base, eligible=results,
                       truncated=[mid for mid in order if mid not in results]))
    write(RECEIPT, dict(inputs=hashes, scores_sha256=digest(RESULT)))


if __name__ == '__main__':
    main()
