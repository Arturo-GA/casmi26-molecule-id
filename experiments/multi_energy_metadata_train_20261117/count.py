import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import time
CPU0 = time.process_time()
import collections
import ctypes
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUNDLE = ROOT / 'experiments/structural_transform_multiadduct_20261117/data/bundle'
BRIDGE = ROOT / 'experiments/generator_deployment_metadata_20261117'
sys.path.insert(0, str(ROOT / 'experiments/pubchem_membership_20261116'))
import check_membership as limits
limits.MEMORY_LIMIT = 1 << 30

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def guard():
    assert time.process_time() - CPU0 < 30, 'Metadata diagnostic CPU cap'
    return limits.memory()

def main():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    assert kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 16)
    controls = limits.resource_limits()
    assert not (HERE / 'FREEZE.json').exists()
    assert sha(BUNDLE / 'bundle_manifest.json') == '29c8269685e7877077e4e8c5800a6256d2e0091ca5e97d24651fff28ad165cfd'
    manifest = read(BUNDLE / 'bundle_manifest.json')
    pins = {name: sha(BUNDLE / name) for name in ('identity_metadata.npz', 'spectra.npz', 'train_labels.npz')}
    assert all(pins[n] == manifest['files'][n]['sha256'] for n in pins)
    amap_path = BRIDGE / 'data/acquisition_map.json'
    assert sha(amap_path) == '0437ef93cd63a7e49e2562db6b26f7c3640f551f5ba768bf26ec240abcb952db'
    save(HERE / 'FREEZE.json', {'before_counts': True, 'source_sha256': pins,
         'acquisition_map_sha256': sha(amap_path), 'code_sha256': sha(__file__),
         'protocol_sha256': sha(HERE / 'PROTOCOL.txt'), 'controls': controls, 'cpu_limit': 30})
    amap = [json.loads(c) for c in read(amap_path)]
    with np.load(BUNDLE / 'identity_metadata.npz', allow_pickle=False) as data:
        split = data['split']
    with np.load(BUNDLE / 'spectra.npz', allow_pickle=False) as data:
        identities = data['identity']
        acquisitions = data['acquisition']
    selected = split[identities] == 0
    identities, acquisitions = identities[selected], acquisitions[selected]
    unique_acqs = collections.defaultdict(set)
    for i, a in zip(identities, acquisitions):
        unique_acqs[int(i)].add(int(a))
    assert set(unique_acqs) == set(map(int, np.flatnonzero(split == 0)))
    singles = collections.defaultdict(lambda: collections.defaultdict(set))
    adducts_at_energy = collections.defaultdict(lambda: collections.defaultdict(set))
    stepped_ids = set()
    counts_by_adduct = collections.defaultdict(collections.Counter)
    for identity, codes in unique_acqs.items():
        guard()
        for a in codes:
            inst, adduct, energy, unit = amap[a]
            assert inst == 'timstof' and unit == 'ev'
            energy = tuple(energy)
            adducts_at_energy[identity][energy].add(adduct)
            if len(energy) == 1:
                singles[identity][adduct].add(energy[0])
            else:
                stepped_ids.add(identity)
        for adduct, energies in singles[identity].items():
            counts_by_adduct[adduct]['identities_with_any_single_energy'] += bool(energies)
            counts_by_adduct[adduct]['identities_with_two_or_more'] += len(energies) >= 2
            counts_by_adduct[adduct]['identities_with_three_or_more'] += len(energies) >= 3
    with np.load(BUNDLE / 'train_labels.npz', allow_pickle=False) as data:
        pairs = data['positive_pairs']
    pair_counts = collections.Counter()
    pair_adduct_counts = collections.Counter()
    for left, right in pairs:
        assert split[left] == split[right] == 0
        common = {a: singles[int(left)][a] & singles[int(right)][a]
                  for a in singles[int(left)] if a in singles[int(right)]}
        pair_counts['at_least_one_shared_single_energy'] += any(len(e) >= 1 for e in common.values())
        pair_counts['at_least_two_shared_single_energies_same_adduct'] += any(len(e) >= 2 for e in common.values())
        pair_counts['at_least_three_shared_single_energies_same_adduct'] += any(len(e) >= 3 for e in common.values())
        for adduct, energies in common.items():
            if len(energies) >= 2:
                pair_adduct_counts[adduct] += 1
    result = {'status': 'COMPLETE_METADATA_INVENTORY_NO_SIGNAL_TEST',
              'original_train_identities': len(unique_acqs), 'train_views': len(identities),
              'identities_with_any_stepped_acquisition': len(stepped_ids),
              'identities_with_two_single_energies_same_adduct': sum(any(len(e) >= 2 for e in singles[i].values()) for i in unique_acqs),
              'identities_with_three_single_energies_same_adduct': sum(any(len(e) >= 3 for e in singles[i].values()) for i in unique_acqs),
              'identities_with_two_adducts_same_complete_energy_tuple': sum(any(len(a) >= 2 for a in adducts_at_energy[i].values()) for i in unique_acqs),
              'single_energy_counts_by_adduct': {a: dict(c) for a, c in counts_by_adduct.items()},
              'certified_train_pairs': len(pairs), 'pair_counts': dict(pair_counts),
              'pairs_with_two_common_single_energies_by_adduct': dict(pair_adduct_counts),
              'stepped_observation_split_into_fake_single_energies': False,
              'query_truths_structures_peaks_or_scores_read': False, 'tg02_changed': False,
              'cpu_seconds': time.process_time() - CPU0, 'memory': guard(),
              'freeze_sha256': sha(HERE / 'FREEZE.json'), 'gpu_used': False, 'cloud_usd': 0}
    save(HERE / 'SUMMARY.json', result)
    print(json.dumps(result), flush=True)

if __name__ == '__main__':
    main()
