"""Retrospective membership of the MFSA labels in available .531 candidate tables."""

import argparse
from functools import lru_cache
from hashlib import sha256 as array_hash
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import RDLogger

from full1_pool import HERE, MFSA, read, save, sha256
from coverage_trace import (CORE_MASS, INPUTS, POOL, CoconutUnpickler, all_matches,
                            check_external, frozen_pubchem, mounted_catalogue, table)


def run(key):
    cohort = read(MFSA / 'cohort_manifest.json')
    label_file = MFSA / 'labels.json'
    assert sha256(label_file) == cohort['labels_sha256']
    assert cohort['blind'] == read(HERE / 'full1_freeze.json')['panel']
    labels = {r['molecule_id']: r for r in read(label_file)}
    targets = {mid: row['mass'] for mid, row in read(HERE / 'windows.json').items()}
    assert set(labels) == set(targets)
    mounted, expected = mounted_catalogue()
    sources = {}

    def pin(relative):
        path = INPUTS / relative
        sources[relative] = check_external(path, relative, mounted, expected)
        return path

    pool = pd.read_parquet(pin(POOL), columns=['key', 'smiles', 'mass', 'src'])
    with pin('coconut-casmi26-candidates/coco_meta.pkl').open('rb') as file:
        coconut = CoconutUnpickler(file).load()
    coco_mass = np.load(pin('coconut-casmi26-candidates/coco_mass.npy'), allow_pickle=False)
    assert len(coconut['keys']) == len(coco_mass) == len(coconut['smiles'])
    coconut = pd.DataFrame({'key': coconut['keys'], 'smiles': coconut['smiles'], 'mass': coco_mass})
    bio = pd.read_parquet(pin('casmi-chebi-lmsd-structures/bio_structures.parquet'))
    pools = {'e1_main_pool': table(pool, 'key', 'smiles', 'mass'),
             'e2_coconut': table(coconut, 'key', 'smiles', 'mass'),
             'bio_base': table(bio, 'inchikey14', 'smiles', 'monoisotopic_mass')}
    pc_masses = {}
    for source in ('delta', 'growth'):
        data = pd.read_csv(pin(f'{source}_pubchem_tier.csv'), usecols=['ik14', 'smiles', 'mass'])
        packed = BytesIO()
        pc_masses[source] = data.mass.to_numpy()
        np.save(packed, pc_masses[source], allow_pickle=False)
        rel = f'{source}_pc_mass.npy'
        expected_mass = mounted[rel]
        actual_hash = array_hash(packed.getvalue()).hexdigest()
        assert actual_hash == expected_mass['sha256'] and packed.tell() == expected_mass['bytes']
        sources[rel] = {'sha256': actual_hash, 'bytes': packed.tell(), 'runtime': expected_mass['path'],
                        'verification': 'byte_identical_reconstruction_from_verified_csv'}
        pools[f'pc_{source}'] = table(data, 'ik14', 'smiles', 'mass')
    tables = {name: all_matches(pool, labels, targets, key) for name, pool in pools.items()}
    core = frozen_pubchem(pin, labels, targets)
    pc_masses['core'] = np.load(INPUTS / CORE_MASS, mmap_mode='r', allow_pickle=False)
    assert CORE_MASS in sources and 'pc_ik14.npy' in sources
    exp19 = pd.read_csv(HERE / 'full1_pool_evaluation.csv').set_index('molecule_id')
    rows = []
    for mid, target in targets.items():
        row = {'molecule_id': mid, 'target': target, 'truth_in_exp19_proposals': bool(exp19.at[mid, 'exp19_contains_truth']),
               'window': 'local_tautomer_key_30ppm_or_direct_raw_key', 'exact_0531_top25': 'undetermined', **core[mid]}
        tol = target * 1e-5
        for source, masses in pc_masses.items():
            row[f'pc_{source}_mass_rows_10ppm'] = int(masses.searchsorted(target + tol, side='right') -
                                                       masses.searchsorted(target - tol, side='left'))
        row['pc_all_mass_rows_10ppm'] = sum(row[f'pc_{source}_mass_rows_10ppm'] for source in pc_masses)
        for name, results in tables.items():
            member = results[mid]
            ppm = member['ppm']
            row.update({f'{name}_official_match': member['found_metric'], f'{name}_official_match_ppm': ppm,
                        f'{name}_official_match_10ppm': ppm is not None and abs(ppm) <= 10})
        rows.append(row)
    results = pd.DataFrame(rows)
    results.to_csv(HERE / 'candidate_census.csv', index=False)
    short = results[results.truth_in_exp19_proposals]
    columns = [*results.filter(regex='official_match$|official_match_10ppm$').columns]
    summary = {'molecules': len(results), 'exp19_truth_proposals': len(short),
               'counts': {name: int(results[name].sum()) for name in columns},
               'exp19_counts': {name: int(short[name].sum()) for name in columns},
               'raw_pc_key_any': int(results.pc_core_key_rows.gt(0).sum()),
               'raw_pc_key_10ppm': int(results.pc_core_key_ppm.abs().le(10).sum()),
               'exp19_raw_pc_key_any': int(short.pc_core_key_rows.gt(0).sum()),
               'exp19_raw_pc_key_10ppm': int(short.pc_core_key_ppm.abs().le(10).sum()),
               'pc_mass_window_n10_min': int(results.pc_all_mass_rows_10ppm.min()),
               'pc_mass_window_n10_max': int(results.pc_all_mass_rows_10ppm.max()),
               'pc_mass_windows_at_or_below_prescreen_cap_5000': int(results.pc_all_mass_rows_10ppm.le(5000).sum()),
               'raw_pc_index_missing_rows': int(results.pc_core_unmatched_index_rows_global.iloc[0]),
               'sources': sources, 'final_0531_certified_queries': 0}
    save(HERE / 'candidate_census.json', summary)
    print({name: value for name, value in summary.items() if name != 'sources'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / 'tools'))
    from metric_key import metric_key

    RDLogger.DisableLog('rdApp.*')
    run(lru_cache(None)(metric_key))
