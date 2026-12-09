"""Score the fixed Exp46/Exp19 Rypar candidate union with three Full1 views."""

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import Descriptors
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PANEL = ROOT / 'exp03/panel'
NATIVE = PANEL / 'blind/casmi_blind_panel.parquet'
EXPANDED = HERE.parent / 'rypar_expanded.parquet'
PARITY = ROOT / 'exp19/competition_candidate/parity/rypar_head_tail.csv'
LIBRARY = ROOT / 'exp46/library.json'
sys.path[:0] = [str(ROOT / name) for name in ('baseline', 'exp46', 'research_wide', 'exp15')]
from score_fpnet import BITS, CHECKPOINT, chem, load_bank, sha256, view_items
from coverage_trace import check_external, mounted_catalogue
from infer import get_windows
from library import join
from audit_lists import scorer

ARMS = ('native', 'expanded', 'donor')


def read(path):
    return json.loads(path.read_bytes())


def save(path, item):
    path.write_text(json.dumps(item, indent=2) + '\n', encoding='utf-8')


def donor_control(original, expanded):
    additional = expanded.iloc[len(original):].copy()
    all_views = {adduct: group for adduct, group in expanded.groupby('adduct')}
    replacement, audit = [], {}
    for row in additional.to_dict('records'):
        adduct = row['adduct']
        eligible = all_views[adduct]
        eligible = eligible[eligible.molecule_id.ne(row['molecule_id'])].copy()
        if eligible.empty:
            audit[row['spectrum_id']] = {'adduct': adduct, 'donor': None, 'status': 'native_views_retained'}
            continue
        eligible['distance'] = eligible.precursor_mz.sub(row['precursor_mz']).abs()
        donor = eligible.sort_values(['distance', 'spectrum_id'], kind='stable').iloc[0]
        shifted = np.asarray(donor.ms2_mzs) + row['precursor_mz'] - donor.precursor_mz
        keep = np.isfinite(shifted) & (shifted > 0)
        intensities = np.asarray(donor.ms2_normalized_intensities)[keep]
        assert keep.any() and intensities.max() > 0
        row['ms2_mzs'] = shifted[keep].tolist()
        row['ms2_normalized_intensities'] = (intensities / intensities.max()).tolist()
        replacement.append(row)
        audit[row['spectrum_id']] = {'adduct': adduct, 'donor': donor.spectrum_id,
                                    'donor_molecule': donor.molecule_id, 'precursor_difference_da': float(donor.distance),
                                    'status': 'recipient_metadata_and_shifted_donor_peaks'}
    control = pd.concat([original, pd.DataFrame(replacement, columns=original.columns)], ignore_index=True)
    return control, audit


def candidate_pool(native, key):
    assert sha256(PARITY) == read(ROOT / 'exp23/rypar_official.json')['policies']['ice_tail']['lists_sha256']
    assert sha256(LIBRARY) == read(ROOT / 'exp46/freeze.json')['library']
    baseline = pd.read_csv(PARITY, dtype=str, keep_default_na=False).set_index('molecule_id')
    lib = read(LIBRARY)
    window = get_windows(lib)
    native_masses = pd.Series(chem.neutral_mass(native.precursor_mz, native.adduct)).groupby(native.molecule_id).median()
    result, routes = [], {}
    assert set(baseline.index) == set(native_masses.index)
    for mid, mass in native_masses.items():
        candidates = {}
        by_key = defaultdict(list)
        for core, chain, *_ in window(mass):
            s = join(lib['cores'][core][0], lib['chains'][chain][0])
            mol = Chem.MolFromSmiles(s)
            if mol is None or abs(Descriptors.ExactMolWt(mol)-mass) > mass * 1e-5:
                continue
            ident = key(s)
            if ident:
                candidates.setdefault(ident, [s, True, False])
                by_key[ident].append([core, chain])
        routes[mid] = dict(by_key)
        for s in baseline.at[mid, 'smiles'].split(';'):
            ident = key(s) if s else None
            if ident:
                candidates.setdefault(ident, [s, False, False])[2] = True
        result.extend((mid, id_, *details) for id_, details in candidates.items())
    frame = pd.DataFrame(result, columns=['molecule_id', 'metric_key', 'smiles', 'in_exp46', 'in_exp19'])
    return frame.sort_values(['molecule_id', 'metric_key']).reset_index(drop=True), routes


def freeze(key):
    spec = read(HERE.parent / 'expanded_manifest.json')
    assert sha256(NATIVE) == spec['original'] == read(NATIVE.with_name('blind_manifest.json'))['sha256']
    assert sha256(EXPANDED) == spec['data'] and sha256(HERE.parent / 'PROTOCOL.md') == spec['protocol']
    native_table, extended_table = pq.read_table(NATIVE), pq.read_table(EXPANDED)
    assert len(native_table) == 80 and len(extended_table) == 86 and extended_table.slice(0, 80).equals(native_table)
    native, expanded = native_table.to_pandas(), extended_table.to_pandas()
    assert list(native.columns) == list(expanded.columns) and native.spectrum_id.is_unique and expanded.spectrum_id.is_unique
    donor, assignments = donor_control(native, expanded)
    cands, routes = candidate_pool(native, key)
    assert cands.molecule_id.nunique() == 43 and not cands.duplicated(['molecule_id', 'metric_key']).any()
    cands.to_parquet(HERE / 'candidates.parquet', index=False)
    save(HERE / 'exp46_routes.json', routes)
    save(HERE / 'donors.json', assignments)
    observed = [HERE / f for f in ('candidates.parquet', 'exp46_routes.json', 'donors.json')]
    sources, expected = mounted_catalogue()
    model_checks = {'bits': check_external(BITS, 'casmi26-v2-pool/fp_bits.npy', sources, expected),
                    'ckpt': check_external(CHECKPOINT, 'casmi26-fpnet-full1/fpnet_full1.pt', sources, expected)}
    model = load_bank()
    training_adducts = model.models[0].ad.num_embeddings
    adducts = {adduct: {'index': chem.adduct_index(adduct), 'mass_corrected': adduct in chem.ADDUCTS,
                        'in_embedding': chem.adduct_index(adduct) < training_adducts and adduct in chem.ADDUCT_IX}
               for adduct in sorted(expanded.adduct.unique())}
    assert all(record['in_embedding'] and record['mass_corrected'] for record in adducts.values())
    print('Frozen candidate union', len(cands), 'Exp46 subset', int(cands.in_exp46.sum()), 'supported adducts', adducts, flush=True)

    @lru_cache(None)
    def fingerprint(smiles):
        normalized = chem.standardize_smiles(smiles)
        if normalized is None:
            return None
        return chem.raw_fingerprint(normalized)

    bits = np.load(BITS, allow_pickle=False)
    logits = {}
    with torch.inference_mode():
        for name, data in zip(ARMS, (native, expanded, donor), strict=True):
            records = {}
            for mid, rows in data.groupby('molecule_id', sort=True):
                singles, merged = view_items(rows)
                records[mid] = (model.logits(singles).mean(0)+model.logits(merged).mean(0))*0.5
            assert set(records) == set(cands.molecule_id)
            logits[name] = records
    out = []
    for mid, candidates in cands.groupby('molecule_id', sort=True):
        candidates = candidates.copy()
        fp = [fingerprint(s) for s in candidates.smiles]
        good = np.array([x is not None for x in fp], dtype=bool)
        selected = np.stack([x[bits] for x in fp if x is not None]).astype(np.float32)
        for name in ARMS:
            score = np.full(len(fp), np.nan, dtype=np.float32)
            score[good] = selected @ logits[name][mid]
            candidates[f'fz_{name}'] = score
            candidates[f'rank_{name}'] = candidates[f'fz_{name}'].rank(method='max', ascending=False).astype('Int64')
            candidates[f'rank_{name}_exp46'] = candidates[f'fz_{name}'].where(candidates.in_exp46).rank(method='max', ascending=False).astype('Int64')
        out.append(candidates)
    scores = HERE / 'scores.parquet'
    pd.concat(out, ignore_index=True).to_parquet(scores, index=False)
    observed.append(scores)
    save(HERE / 'freeze.json', {'protocol': sha256(HERE / 'PROTOCOL.md'), 'script': sha256(Path(__file__)), 'models': model_checks,
                               'adducts': adducts, 'model_embedding_size': training_adducts,
                               'inputs': {str(p.relative_to(ROOT)): sha256(p) for p in
                                          (NATIVE, EXPANDED, PARITY, LIBRARY, HERE.parent / 'expanded_manifest.json')},
                               'artifacts': {p.name: sha256(p) for p in observed}})


def evaluate():
    frozen = read(HERE / 'freeze.json')
    assert frozen['protocol'] == sha256(HERE / 'PROTOCOL.md') and frozen['script'] == sha256(Path(__file__))
    assert all(sha256(ROOT / p) == h for p, h in frozen['inputs'].items())
    assert all(sha256(HERE / p) == h for p, h in frozen['artifacts'].items())
    labels = pd.read_json(PANEL / 'labels.json').set_index('molecule_id')
    extra = pd.read_parquet(EXPANDED).iloc[80:].set_index('molecule_id')
    natives = pd.read_parquet(NATIVE).groupby('molecule_id').adduct.agg(set)
    assignments = read(HERE / 'donors.json')
    scored = pd.read_parquet(HERE / 'scores.parquet')
    truth = scored[scored.metric_key.eq(scored.molecule_id.map(labels.truth_metric_key))].set_index('molecule_id')
    result = labels[['name']].join(truth.drop(columns=['metric_key', 'smiles'], errors='ignore'))
    result['new_adduct'] = extra.adduct
    result['has_same_adduct_donor'] = extra.spectrum_id.map(lambda s: bool(assignments[s]['donor']))
    result['native_negative_only'] = natives.map(lambda s: s == {'[M-H]-'})
    module = scorer()
    for f in ('canonicalize_smiles_to_ik14', 'heavy_atom_composition'):
        module[f] = lru_cache(None)(module[f])
    for arm in ARMS:
        ranges = scored.sort_values([f'fz_{arm}', 'metric_key'], ascending=[False, True], kind='stable', na_position='last')
        ranks = ranges.dropna(subset=[f'fz_{arm}']).groupby('molecule_id').head(25).groupby('molecule_id').smiles.agg(';'.join)
        for mid in labels.index:
            query = labels.loc[[mid], ['smiles']].reset_index()
            output = pd.DataFrame({'molecule_id': [mid], 'smiles': [ranks.get(mid, '')]})
            result.at[mid, f'rr25_{arm}'] = module['score'](query, output, 'molecule_id')
    result.to_csv(HERE / 'evaluated.csv', index_label='molecule_id')
    subsets = {'all': result, 'six_added_views': result.loc[extra.index],
               'same_adduct_donor_available': result.loc[extra.index][lambda frame: frame.has_same_adduct_donor],
               'dehydrated_positive': result[result.new_adduct.eq('[M-H2O+H]+')]}
    summary = {}
    for subset, frame in subsets.items():
        summary[subset] = {'queries': len(frame), 'truth_in_exp46': int(frame.in_exp46.eq(True).sum()), 'arms': {}}
        for arm in ARMS:
            score = frame[f'rr25_{arm}']
            summary[subset]['arms'][arm] = {'top1': int(score.eq(1).sum()), 'top25': int(score.gt(0).sum()),
                                            'mrr25': float(score.mean()), 'rank_exp46': frame[f'rank_{arm}_exp46'].dropna().tolist()}
    save(HERE / 'results.json', summary)
    print({k: {arm: v['mrr25'] for arm, v in u['arms'].items()} for k, u in summary.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['freeze', 'evaluate'])
    parser.add_argument('--repo', required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / 'tools'))
    from metric_key import metric_key

    assert rdBase.rdkitVersion == '2026.03.3'
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    if args.phase == 'freeze':
        freeze(lru_cache(None)(metric_key))
    else:
        evaluate()
