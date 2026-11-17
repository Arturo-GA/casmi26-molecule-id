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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / 'data'
SOURCE = ROOT / 'experiments/structural_transform_multiadduct_20261117/data/bundle'
BUNDLE_SHA = '29c8269685e7877077e4e8c5800a6256d2e0091ca5e97d24651fff28ad165cfd'
PRIOR_ALLOWANCE = 1.0
sys.path.insert(0, str(ROOT / 'experiments/pubchem_membership_20261116'))
import check_membership as limits
limits.MEMORY_LIMIT = 1 << 30

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def guard():
    assert time.process_time() - CPU0 + PRIOR_ALLOWANCE < 60, 'PJ01 view preparation CPU cap'
    return limits.memory()

def main():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    assert kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 16)
    controls = limits.resource_limits()
    assert not (HERE / 'FREEZE.json').exists(), 'Preserve previous attempt'
    assert sha(SOURCE / 'bundle_manifest.json') == BUNDLE_SHA
    manifest = json.loads((SOURCE / 'bundle_manifest.json').read_text())
    names = ('train_labels.npz', 'identity_metadata.npz', 'spectra.npz')
    pins = {n: sha(SOURCE / n) for n in names}
    assert all(pins[n] == manifest['files'][n]['sha256'] for n in names)
    with np.load(SOURCE / 'train_labels.npz', allow_pickle=False) as source:
        labels = {k: source[k] for k in source.files}
    pairs = labels['positive_pairs']
    ids = np.unique(pairs)
    assert pairs.shape == (1958, 2) and len(ids) == 3043
    with np.load(SOURCE / 'identity_metadata.npz', allow_pickle=False) as source:
        split = source['split']
        component = source['component']
    assert np.all(split[ids] == 0)
    assert np.array_equal(component[pairs[:, 0]], component[pairs[:, 1]])
    assert np.array_equal(component[pairs[:, 0]], labels['pair_component'])
    freeze = {
        'before_spectral_values': True, 'bundle_manifest_sha256': BUNDLE_SHA,
        'source_sha256': pins, 'code_sha256': sha(__file__),
        'protocol_sha256': sha(HERE / 'PROTOCOL.txt'), 'cpu_cap': 60,
        'schema_inspection_wall_upper_allowance_seconds': PRIOR_ALLOWANCE,
        'controls': controls, 'structures_read': False, 'query_truths_read': False,
    }
    save(HERE / 'FREEZE.json', freeze)
    DATA.mkdir(exist_ok=True)
    with np.load(SOURCE / 'spectra.npz', allow_pickle=False) as source:
        source_identity = source['identity']
        view_indices = np.flatnonzero(np.isin(source_identity, ids)).astype(np.int32)
        out = {'global_view_index': view_indices}
        for key in source.files:
            guard()
            values = source[key]
            out[key] = values if key == 'acquisition_meta' else values[view_indices]
            if key != 'acquisition_meta':
                assert np.array_equal(out[key], values[view_indices])
        out['local_identity'] = np.searchsorted(ids, out['identity']).astype(np.int32)
    assert np.array_equal(ids[out['local_identity']], out['identity'])
    assert set(map(int, out['identity'])) == set(map(int, ids))
    by_identity = {}
    for row, (identity, acquisition) in enumerate(zip(out['identity'], out['acquisition'])):
        by_identity.setdefault(int(identity), {}).setdefault(int(acquisition), []).append(row)
    contexts = {'pair_index': [], 'acquisition': [], 'left_offsets': [0], 'right_offsets': [0],
                'left_view_indices': [], 'right_view_indices': []}
    pair_views = 0
    for pidx, (left, right) in enumerate(pairs):
        guard()
        left_by_acq, right_by_acq = by_identity[int(left)], by_identity[int(right)]
        common = sorted(set(left_by_acq) & set(right_by_acq))
        assert common, 'Every certified TRAIN pair must retain a compatible acquisition'
        for acquisition in common:
            contexts['pair_index'].append(pidx)
            contexts['acquisition'].append(acquisition)
            lv, rv = left_by_acq[acquisition], right_by_acq[acquisition]
            assert np.all(out['identity'][lv] == left) and np.all(out['identity'][rv] == right)
            assert np.all(out['acquisition'][lv] == acquisition) and np.all(out['acquisition'][rv] == acquisition)
            contexts['left_view_indices'].extend(lv)
            contexts['right_view_indices'].extend(rv)
            contexts['left_offsets'].append(len(contexts['left_view_indices']))
            contexts['right_offsets'].append(len(contexts['right_view_indices']))
            pair_views += len(lv) * len(rv)
    contexts = {k: np.asarray(v, dtype=np.int32) for k, v in contexts.items()}
    np.savez(DATA / 'views.npz', **out)
    np.savez(DATA / 'train_labels.npz', **labels)
    np.savez(DATA / 'identity_metadata.npz', global_identity=ids, component=component[ids])
    np.savez(DATA / 'contexts.npz', **contexts)
    for name in names:
        assert sha(SOURCE / name) == pins[name]
    with np.load(DATA / 'views.npz', allow_pickle=False) as restored:
        assert set(restored.files) == set(out)
        assert all(np.array_equal(restored[k], v) for k, v in out.items())
    files = {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in sorted(DATA.glob('*.npz'))}
    memory = guard()
    result = {
        'status': 'COMPLETE_TRAIN_ONLY_NUMERICAL_VIEWS',
        'identities': len(ids), 'pairs': len(pairs), 'views': len(view_indices),
        'acquisition_contexts': len(contexts['pair_index']), 'all_pair_view_combinations': pair_views,
        'adduct_order': manifest['adduct_order'], 'fixed_top_peaks': out['mz'].shape[1],
        'retained_intensity_mean': float(out['retained_intensity_fraction'].mean()),
        'retained_intensity_minimum': float(out['retained_intensity_fraction'].min()),
        'source_mapping_verified': True, 'all_endpoints_original_train': True,
        'files': files, 'freeze_sha256': sha(HERE / 'FREEZE.json'),
        'cpu_seconds': time.process_time() - CPU0,
        'schema_inspection_upper_allowance': PRIOR_ALLOWANCE,
        'cpu_total_with_schema_allowance': time.process_time() - CPU0 + PRIOR_ALLOWANCE,
        'wall_seconds': time.monotonic() - WALL0, 'memory': memory,
        'new_structures_decoded': 0, 'query_truths_read': False, 'gpu_used': False, 'cloud_usd': 0,
    }
    save(HERE / 'SUMMARY.json', result)
    print(json.dumps(result), flush=True)

if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        save(HERE / 'STOPPED.json', {'status': 'INCOMPLETE', 'error_type': type(error).__name__,
             'cpu_seconds': time.process_time() - CPU0, 'schema_inspection_upper_allowance': PRIOR_ALLOWANCE})
        raise
