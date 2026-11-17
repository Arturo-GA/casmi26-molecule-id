import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import time
CPU0 = time.process_time()
WALL0 = time.monotonic()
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
BRIDGE = ROOT / 'experiments/generator_deployment_metadata_20261117'
ROSTER = ROOT / 'experiments/allowed_roster_metadata_20261117'
BUNDLE = ROOT / 'experiments/structural_transform_multiadduct_20261117/data/bundle'
GROUPS = ROOT / 'experiments/fragment_subgraph_signal_20261117/data/dev_groups.json'
QUERIES = ROOT / '.cache/r90_transfer/dev_queries.parquet'
sys.path.insert(0, str(ROOT / 'experiments/pubchem_membership_20261116'))
import check_membership as limits
limits.MEMORY_LIMIT = 1 << 30

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def guard():
    assert time.process_time() - CPU0 + 1 < 60, 'TG02 export budget'
    return limits.memory()

def acq_code(s):
    inst = str(s.get('instrument_type') or '').strip().casefold()
    units = str(s.get('collision_energy_orig_units') or '').strip().casefold()
    adduct = str(s.get('adduct') or '')
    ce = s.get('collision_energy_ev') or []
    if not inst or not adduct or units != 'ev' or not ce:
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
    bridge_freeze = read(BRIDGE / 'FREEZE.json')
    bridge = read(BRIDGE / 'SUMMARY.json')
    assert bridge['status'] == 'COMPLETE_METADATA_ONLY_NO_SCORES'
    assert sha(BRIDGE / 'FREEZE.json') == bridge['freeze_sha256']
    pins = bridge_freeze['source_sha256']
    assert sha(GROUPS) == pins['groups'] and sha(QUERIES) == pins['queries']
    assert sha(BUNDLE / 'bundle_manifest.json') == pins['bundle']
    for name, entry in bridge['outputs'].items():
        assert sha(BRIDGE / 'data' / name) == entry['sha256']
    hash_receipt = read(ROSTER / 'DEV_HASH_SUMMARY.json')
    hashes_path = ROSTER / 'data/dev_all_adduct_hashes.json'
    assert sha(hashes_path) == hash_receipt['output_sha256']
    freeze = {'before_query_peaks': True, 'source_sha256': pins,
              'bridge_summary_sha256': sha(BRIDGE / 'SUMMARY.json'),
              'hash_exclusion_sha256': sha(hashes_path), 'code_sha256': sha(__file__),
              'protocol_sha256': sha(HERE / 'PROTOCOL.txt'), 'controls': controls,
              'cpu_limit': 60, 'prior_schema_wall_upper_allowance': 1.0,
              'query_truths_or_structures_read': False}
    save(HERE / 'FREEZE.json', freeze)
    groups = read(GROUPS)
    ids = sorted(groups)
    assert len(ids) == 301 and all(isinstance(v, int) for v in groups.values())
    id_index = {identity: i for i, identity in enumerate(ids)}
    metadata = read(BRIDGE / 'data/query_metadata_and_workload.json')
    assert [row['molecule_id'] for row in metadata] == ids
    expected = {(row['molecule_id'], obs['spectrum_id']): obs for row in metadata for obs in row['observations']}
    assert len(expected) == 1452
    acquisitions = read(BRIDGE / 'data/acquisition_map.json')
    acq_index = {c: i for i, c in enumerate(acquisitions)}
    manifest = read(BUNDLE / 'bundle_manifest.json')
    adducts = manifest['adduct_order']
    hashsets = read(hashes_path)
    exact, l1 = set(), set()
    cols = ['molecule_id', 'spectrum_id', 'ms2_mzs', 'ms2_normalized_intensities',
            'precursor_mz', 'adduct', 'instrument_type', 'collision_energy_ev',
            'collision_energy_orig_units']
    rows = []
    source = pq.ParquetFile(QUERIES, pre_buffer=False, memory_map=False)
    for batch in source.iter_batches(batch_size=256, columns=cols, use_threads=False):
        guard()
        batch_ids = batch.column(batch.schema.get_field_index('molecule_id')).to_pylist()
        positions = [i for i, identity in enumerate(batch_ids) if identity in id_index]
        if positions:
            rows.extend(batch.take(pa.array(positions, type=pa.int64())).to_pylist())
    rows.sort(key=lambda r: (id_index[r['molecule_id']], r['spectrum_id']))
    assert len(rows) == 1452 and len({(r['molecule_id'], r['spectrum_id']) for r in rows}) == 1452
    n = len(rows)
    out = {'mz': np.zeros((n, 96), np.float64), 'intensity': np.zeros((n, 96), np.float32),
           'mask': np.zeros((n, 96), bool), 'precursor': np.zeros(n, np.float64),
           'identity': np.zeros(n, np.int32), 'acquisition': np.zeros(n, np.int32),
           'adduct_id': np.zeros(n, np.int8), 'retained_intensity_fraction': np.zeros(n, np.float32),
           'original_peak_count': np.zeros(n, np.int32)}
    for slot, row in enumerate(rows):
        guard()
        old = expected[(row['molecule_id'], row['spectrum_id'])]
        assert all(row[k] == value for k, value in old.items())
        masses = np.asarray(row['ms2_mzs'], np.float64)
        weights = np.asarray(row['ms2_normalized_intensities'], np.float64)
        assert len(masses) == len(weights) > 0 and np.isfinite(masses).all() and np.isfinite(weights).all()
        assert (masses > 0).all() and (weights >= 0).all() and weights.sum() > 0
        order = np.lexsort((weights, masses))
        original_values = np.column_stack((masses[order], weights[order])).astype('<f8')
        exact.add(hashlib.sha256(original_values.tobytes()).hexdigest())
        original_values[:, 1] /= original_values[:, 1].sum()
        l1.add(hashlib.sha256(original_values.tobytes()).hexdigest())
        original = np.arange(len(masses))
        keep = np.lexsort((original, masses, -weights))[:96]
        keep = keep[np.lexsort((keep, masses[keep]))]
        k = len(keep)
        total = weights[keep].sum()
        out['mz'][slot, :k] = masses[keep]
        out['intensity'][slot, :k] = weights[keep] / total
        out['mask'][slot, :k] = True
        out['precursor'][slot] = row['precursor_mz']
        assert np.isfinite(out['precursor'][slot]) and out['precursor'][slot] > 0
        out['identity'][slot] = id_index[row['molecule_id']]
        out['acquisition'][slot] = acq_index.get(acq_code(row), -1)
        out['adduct_id'][slot] = adducts.index(row['adduct']) if row['adduct'] in adducts else -1
        out['retained_intensity_fraction'][slot] = total / weights.sum()
        out['original_peak_count'][slot] = len(masses)
    assert exact == set(hashsets['exact']) and l1 == set(hashsets['l1'])
    assert set(map(int, out['identity'])) == set(range(301))
    assert np.count_nonzero(out['acquisition'] == -1) == 388
    assert np.count_nonzero(out['adduct_id'] == -1) == 21
    with np.load(BUNDLE / 'spectra.npz', allow_pickle=False) as source:
        out['acquisition_meta'] = source['acquisition_meta']
    qmeta = {'group': np.asarray([groups[i] for i in ids], np.int32),
             'domain_ok': np.asarray([x['domain_abstention'] is None for x in metadata], bool),
             'compatible_reference_count': np.asarray([x['compatible_reference_identities'] for x in metadata], np.int32),
             'compatible_view_pairs': np.asarray([x['compatible_view_pairs'] for x in metadata], np.int32)}
    assert int(qmeta['domain_ok'].sum()) == 289
    assert int(np.sum(qmeta['domain_ok'] & (qmeta['compatible_reference_count'] > 0))) == 233
    DATA.mkdir(exist_ok=True)
    np.savez(DATA / 'query_spectra.npz', **out)
    np.savez(DATA / 'query_metadata.npz', **qmeta)
    save(DATA / 'query_ids.json', ids)
    with np.load(DATA / 'query_spectra.npz', allow_pickle=False) as restored:
        assert all(np.array_equal(restored[k], value) for k, value in out.items())
    result = {'status': 'COMPLETE_ALL301_QUERY_VIEWS_NO_TRUTH', 'queries': 301, 'views': n,
              'fixed_top_peaks': 96, 'retained_intensity_mean': float(out['retained_intensity_fraction'].mean()),
              'retained_intensity_minimum': float(out['retained_intensity_fraction'].min()),
              'truncated_views': int(np.sum(out['original_peak_count'] > 96)),
              'unknown_adduct_views': 21, 'absent_acquisition_views': 388,
              'domain_valid_queries': 289, 'domain_and_reference_available_queries': 233,
              'all_original_exact_and_l1_hashes_match': True, 'metadata_mapping_verified': True,
              'all301_included': True, 'protected199_spectra_materialized': False,
              'query_truths_or_structures_read': False, 'scores_or_generation': False,
              'adduct_order': adducts, 'files': {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in sorted(DATA.iterdir())},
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
