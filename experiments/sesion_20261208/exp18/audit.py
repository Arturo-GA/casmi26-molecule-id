"""Verify candidate chemistry and compare the completed blind predictions with local catalogues."""

import json
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors

from build import HERE, OUT, ROOT, SOURCE

sys.path.insert(0, str(ROOT / 'research_wide'))
from coverage_trace import CORE_MASS, INPUTS, MASS_DELTAS, POOL
from squares import PANELS, digest, key


def read(path):
    return json.loads(path.read_bytes())


def window_keys(masses, keys, targets):
    selected = set()
    for target in targets:
        a, b = np.searchsorted(masses, [target * 0.99999, target * 1.00001], side='left')
        selected.update(keys[a:b].tolist())
    return selected


def prior_pairs(panel):
    if panel == 'mfsa':
        return {}
    sim = ROOT / 'exp01/results/novel'
    sources = {'exp12': ROOT / 'exp12/predictions' / f'{panel}.parquet',
               'exp16': ROOT / 'exp16' / panel / 'predictions.parquet',
               'isdb': sim / f'{panel}_lotus_ranked.parquet',
               'iceberg': sim / f'{panel}_ice_ranked.parquet'}
    return {name: set(pd.read_parquet(path, columns=['molecule_id', 'metric_key']).itertuples(index=False, name=None))
            for name, path in sources.items()}


def audit_panel(panel, inputs, existing, pool_keys, pc_mass, pc_keys):
    folder = HERE / panel
    blind_path = inputs / 'blind/casmi_blind_panel.parquet'
    label_path = inputs / 'labels.json'
    candidates = folder / 'predictions.parquet'
    stamp = read(folder / 'freeze.json')
    if stamp['output_sha'] != digest(candidates) or stamp['blind_sha'] != digest(blind_path):
        raise ValueError(f'Frozen prediction or blind input changed in {panel}')
    if stamp['source_sha'] != digest(SOURCE) or stamp['index_sha'] != digest(OUT / 'manifest.json'):
        raise ValueError(f'Wrong fixed catalogue for {panel}')
    manifest = read(inputs / 'manifest.json')
    label_sha = digest(label_path)
    if manifest.get('labels_sha256', label_sha) != label_sha:
        raise ValueError(f'Frozen labels changed in {panel}')
    labels = pd.read_json(label_path).set_index('molecule_id')
    if not labels.index.is_unique or any(key(row.smiles) != row.truth_metric_key for row in labels.itertuples()):
        raise ValueError(f'Invalid official label keys for {panel}')

    observed = defaultdict(set)
    for qid, mz, adduct in pd.read_parquet(blind_path, columns=['molecule_id', 'precursor_mz', 'adduct']).itertuples(index=False):
        if adduct in MASS_DELTAS and np.isfinite(mz):
            observed[qid].add(mz - MASS_DELTAS[adduct])
    rows = pd.read_parquet(candidates)
    pairs = set(rows[['molecule_id', 'metric_key']].itertuples(index=False, name=None))
    if len(pairs) != len(rows) or not set(rows.molecule_id).issubset(labels.index):
        raise ValueError(f'Invalid query/key pairs in {panel}')
    windows = {qid: window_keys(pc_mass, pc_keys, observed[qid]) for qid in set(rows.molecule_id)}
    previous = prior_pairs(panel)
    sim = previous.get('isdb', set()) | previous.get('iceberg', set())
    counts = {name: len(values) for name, values in previous.items()}
    overlap = {name: len(pairs & values) for name, values in previous.items()}
    overlap['either_simulator'] = len(pairs & sim)
    pool_count = pc_count = 0
    exact = []
    max_ppm = 0.0
    for row in rows.itertuples(index=False):
        mol = Chem.MolFromSmiles(row.smiles)
        if (mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1
                or any(a.GetIsotope() or a.GetNumRadicalElectrons() or a.GetAtomMapNum() for a in mol.GetAtoms())):
            raise ValueError(f'Structurally invalid product in {panel} {row.molecule_id}')
        if row.supports < 1 or row.metric_key in existing or key(row.smiles) != row.metric_key:
            raise ValueError(f'Invalid score key, evidence or source novelty in {panel} {row.molecule_id}')
        mass = Descriptors.ExactMolWt(mol)
        ppm = min(abs(mass / target - 1) * 1e6 for target in observed[row.molecule_id])
        if ppm > 10.001:
            raise ValueError(f'Out-of-window product in {panel} {row.molecule_id}: {ppm}')
        max_ppm = max(max_ppm, ppm)
        raw = Chem.MolToInchiKey(mol)[:14]
        in_pool = raw in pool_keys or row.metric_key in pool_keys
        in_pc = any(value.encode('ascii') in windows[row.molecule_id] for value in (raw, row.metric_key))
        pool_count += in_pool
        pc_count += in_pc
        if labels.at[row.molecule_id, 'truth_metric_key'] == row.metric_key:
            pair = row.molecule_id, row.metric_key
            exact.append({'name': labels.at[row.molecule_id, 'name'], 'molecule_id': row.molecule_id,
                          'supports': int(row.supports), 'ppm': ppm, 'pool_key': in_pool, 'pubchem_window_key': in_pc,
                          'in_exp12': pair in previous['exp12'] if previous else None,
                          'in_exp16': pair in previous['exp16'] if previous else None,
                          'in_either_simulator': pair in sim if previous else None})
    return {'labels_sha256': label_sha, 'predictions_sha256': stamp['output_sha'], 'queries': len(labels),
            'unique_structures': rows.metric_key.nunique(), 'query_candidate_pairs': len(rows), 'max_mass_error_ppm': max_ppm,
            'prior_query_candidate_pairs': counts, 'query_candidate_overlap': overlap,
            'main_pool_lower_bound_pairs': pool_count, 'pubchem_mass_window_lower_bound_pairs': pc_count, 'exact': exact}


def main():
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Use the official metric environment')
    existing = set(pd.read_parquet(SOURCE, columns=['scorer_key']).scorer_key)
    pool_keys = set(pd.read_parquet(INPUTS / POOL, columns=['key']).key)
    pc_mass = np.load(INPUTS / CORE_MASS, mmap_mode='r', allow_pickle=False)
    pc_keys = np.load(INPUTS / 'pc_ik14.npy', mmap_mode='r', allow_pickle=False)
    if pc_mass.shape != pc_keys.shape or pc_keys.dtype != np.dtype('S14'):
        raise ValueError('Frozen PubChem arrays are not aligned')
    summary = {}
    for panel, inputs in {**PANELS, 'mfsa': HERE / 'mfsa_panel'}.items():
        summary[panel] = audit_panel(panel, inputs, existing, pool_keys, pc_mass, pc_keys)
        print(panel, summary[panel], flush=True)
    (HERE / 'quality_audit.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
