import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import time
CPU0 = time.process_time()
WALL0 = time.monotonic()
import collections
import ctypes
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / 'data'
TS = ROOT / 'experiments/structural_transform_multiadduct_20261117'
BUNDLE = TS / 'data/bundle'
ROSTER = ROOT / 'experiments/allowed_roster_metadata_20261117'
TG = ROOT / 'experiments/transform_compositional_generator_20261117'
GROUPS = ROOT / 'experiments/fragment_subgraph_signal_20261117/data/dev_groups.json'
QUERIES = ROOT / '.cache/r90_transfer/dev_queries.parquet'
PINS = {'groups': '997367003294474936eb8a480d34e7e98e041b931de6cf2ef0b31514e6fbe1c0',
        'queries': '96cbb71ff738ad25b69dd9b03d735440ed641eb7413d4d40bf427fa9d87fabd4',
        'bundle': '29c8269685e7877077e4e8c5800a6256d2e0091ca5e97d24651fff28ad165cfd'}
sys.path.insert(0, str(ROOT / 'experiments/pubchem_membership_20261116'))
import check_membership as limits
limits.MEMORY_LIMIT = 1 << 30
sys.path.insert(0, str(TG))
import generator as chemistry

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def guard():
    assert time.process_time() - CPU0 + 1 < 60, 'Metadata CPU cap'
    return limits.memory()

def code(s):
    inst = str(s.get('instrument_type') or '').strip().casefold()
    unit = str(s.get('collision_energy_orig_units') or '').strip().casefold()
    adduct = str(s.get('adduct') or '')
    ce = s.get('collision_energy_ev') or []
    if not inst or not adduct or unit != 'ev' or not ce:
        return None
    if any(x is None or not np.isfinite(x) or x < 0 for x in ce):
        return None
    return json.dumps([inst, adduct, sorted(float(x) for x in ce), 'ev'], separators=(',', ':'))

def main():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    assert kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 16)
    controls = limits.resource_limits()
    assert not (HERE / 'FREEZE.json').exists()
    assert sha(GROUPS) == PINS['groups'] and sha(QUERIES) == PINS['queries']
    assert sha(BUNDLE / 'bundle_manifest.json') == PINS['bundle']
    manifest = read(BUNDLE / 'bundle_manifest.json')
    summary = read(TS / 'SUMMARY.json')
    assert sha(TS / 'SUMMARY.json') == manifest['source_gate_summary_sha256']
    source_ids = TS / 'data/identities.jsonl'
    assert sha(source_ids) == summary['outputs']['identities.jsonl']
    source_views = BUNDLE / 'spectra.npz'
    assert sha(source_views) == manifest['files']['spectra.npz']['sha256']
    dev_check = read(ROSTER / 'DEV_HASH_SUMMARY.json')
    dev_freeze = read(ROSTER / 'DEV_HASH_FREEZE.json')
    assert dev_check['views'] == 1452 and dev_check['invalid_views'] == 0
    assert dev_freeze['inputs_sha256'] == {k: PINS[k] for k in ('groups', 'queries')}
    assert sha(ROSTER / 'DEV_HASH_FREEZE.json') == dev_check['freeze_sha256']
    tg_freeze = read(TG / 'FREEZE.json')
    assert sha(TG / 'generator.py') == tg_freeze['generator_sha256']
    freeze = {'before_query_metadata': True, 'source_sha256': PINS,
              'reference_ids_sha256': sha(source_ids), 'reference_views_sha256': sha(source_views),
              'generator_sha256': sha(TG / 'generator.py'), 'code_sha256': sha(__file__),
              'protocol_sha256': sha(HERE / 'PROTOCOL.txt'), 'controls': controls,
              'cpu_limit': 60, 'prior_schema_wall_upper_allowance': 1.0,
              'scores_or_truths': False}
    save(HERE / 'FREEZE.json', freeze)
    allowed = set(read(GROUPS))
    assert len(allowed) == 301
    marker = '"acquisitions":'
    decoder = json.JSONDecoder()
    acquisitions = set()
    lines = 0
    with source_ids.open(encoding='utf-8') as f:
        for line in f:
            guard()
            start = line.index(marker) + len(marker)
            values, _ = decoder.raw_decode(line[start:].lstrip())
            assert isinstance(values, list) and all(isinstance(x, str) for x in values)
            acquisitions.update(values)
            lines += 1
    assert lines == 52189
    acquisitions = sorted(acquisitions)
    acq_index = {c: i for i, c in enumerate(acquisitions)}
    adducts = manifest['adduct_order']
    encoded = np.zeros((len(acquisitions), 15), np.float32)
    for i, raw in enumerate(acquisitions):
        inst, adduct, ce, unit = json.loads(raw)
        assert unit == 'ev'
        encoded[i, :min(4, len(ce))] = np.asarray(ce[:4]) / 100
        encoded[i, 4:8] = [len(ce) / 8, float(len(ce) > 1), float(inst == 'timstof'), float(inst != 'timstof')]
        encoded[i, 8 + adducts.index(adduct)] = 1
    with np.load(source_views, allow_pickle=False) as source:
        assert np.array_equal(encoded, source['acquisition_meta'])
        reference_identity = source['identity']
        reference_acq = source['acquisition']
    assert len(reference_identity) == 85142 and len(np.unique(reference_identity)) == 52189
    references_by_acq = {i: set(map(int, reference_identity[reference_acq == i])) for i in range(len(acquisitions))}
    view_counts = collections.Counter(map(int, reference_acq))
    query_rows = collections.defaultdict(list)
    cols = ['molecule_id', 'spectrum_id', 'precursor_mz', 'adduct', 'instrument_type',
            'collision_energy_ev', 'collision_energy_orig_units']
    source = pq.ParquetFile(QUERIES, pre_buffer=False, memory_map=False)
    for batch in source.iter_batches(batch_size=256, columns=cols, use_threads=False):
        guard()
        ids = batch.column(batch.schema.get_field_index('molecule_id')).to_pylist()
        positions = [i for i, identity in enumerate(ids) if identity in allowed]
        if positions:
            for row in batch.take(pa.array(positions, type=pa.int64())).to_pylist():
                query_rows[row['molecule_id']].append(row)
    assert set(query_rows) == allowed and sum(map(len, query_rows.values())) == 1452
    counts = collections.Counter()
    adduct_counts = collections.Counter()
    by_query = []
    for query in sorted(allowed):
        guard()
        observations = query_rows[query]
        mass_error = None
        try:
            chemistry.mass_context(observations)
        except chemistry.OutsideDomain as error:
            mass_error = str(error)
            counts['domain_error|' + mass_error] += 1
        compatible_ids = set()
        pair_views = 0
        missing_metadata = absent_codes = 0
        for row in observations:
            adduct_counts[row['adduct']] += 1
            c = code(row)
            if c is None:
                missing_metadata += 1
            elif c not in acq_index:
                absent_codes += 1
            else:
                acq = acq_index[c]
                compatible_ids.update(references_by_acq[acq])
                pair_views += view_counts[acq]
        n = len(compatible_ids)
        counts['identities_with_compatible_references'] += bool(n)
        counts['identity_pairs_before_domain_check'] += n
        counts['view_pairs_before_domain_check'] += pair_views
        counts['views_missing_acquisition_metadata'] += missing_metadata
        counts['views_with_acquisition_absent_from_reference'] += absent_codes
        counts['identities_passing_mass_domain'] += mass_error is None
        if mass_error is None:
            counts['usable_identities_with_compatible_references'] += bool(n)
            counts['identity_pairs_after_domain_check'] += n
            counts['view_pairs_after_domain_check'] += pair_views
        by_query.append({'molecule_id': query, 'observations': observations,
                         'compatible_reference_identities': n, 'compatible_view_pairs': pair_views,
                         'domain_abstention': mass_error})
    DATA.mkdir(exist_ok=True)
    save(DATA / 'query_metadata_and_workload.json', by_query)
    save(DATA / 'acquisition_map.json', acquisitions)
    result = {'status': 'COMPLETE_METADATA_ONLY_NO_SCORES', 'queries': 301, 'views': 1452,
              'reference_identities': 52189, 'reference_views': 85142, 'acquisition_codes': len(acquisitions),
              'adduct_counts': dict(adduct_counts), 'counts': dict(counts),
              'query_pool_selected_by_positive_anchor': False, 'protected199_metadata_materialized': False,
              'query_truths_or_structures_read': False, 'spectral_peaks_read': False,
              'source_identity_fields_decoded': ['acquisitions'], 'source_identity_records_fully_decoded': 0,
              'code_mapping_exactly_reproduced': True, 'scores_or_generation': False,
              'outputs': {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in sorted(DATA.glob('*.json'))},
              'freeze_sha256': sha(HERE / 'FREEZE.json'), 'cpu_seconds': time.process_time() - CPU0,
              'cpu_total_with_schema_allowance': time.process_time() - CPU0 + 1,
              'wall_seconds': time.monotonic() - WALL0, 'memory': guard(), 'gpu_used': False, 'cloud_usd': 0}
    save(HERE / 'SUMMARY.json', result)
    print(json.dumps(result), flush=True)

if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        save(HERE / 'STOPPED.json', {'status': 'INCOMPLETE', 'error_type': type(error).__name__,
              'cpu_seconds': time.process_time() - CPU0, 'prior_schema_wall_upper_allowance': 1})
        raise
