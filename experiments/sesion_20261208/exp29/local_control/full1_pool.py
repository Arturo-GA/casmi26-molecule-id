"""Offline MFSA control based only on Full1 f.z and the frozen main pool."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import rdBase
import torch


HERE = Path(__file__).resolve().parent
MFSA = HERE.parent
ROOT = MFSA.parent
QUERY = MFSA / 'blind/casmi_blind_panel.parquet'
POOL = ROOT / 'research_wide/catalogue_inputs/casmi26-v2-pool/pool_meta.parquet'
sys.path[:0] = [str(ROOT / 'baseline'), str(ROOT / 'research_wide'), str(ROOT / 'exp15')]
from audit_lists import METRIC, scorer
from coverage_trace import check_external, mounted_catalogue
from score_fpnet import BITS, CHECKPOINT, chem, load_bank, rank_windows, sha256, view_items


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def verify_inputs():
    frozen = read(MFSA / 'cohort_manifest.json')['blind']
    assert frozen == read(QUERY.with_name('blind_manifest.json')) and sha256(QUERY) == frozen['sha256']
    assert frozen['molecules'] == 40 and frozen['spectra'] == 79
    mounted, expected = mounted_catalogue()
    verified = {'pool': check_external(POOL, 'casmi26-v2-pool/pool_meta.parquet', mounted, expected),
                'bits': check_external(BITS, 'casmi26-v2-pool/fp_bits.npy', mounted, expected),
                'model': check_external(CHECKPOINT, 'casmi26-fpnet-full1/fpnet_full1.pt', mounted, expected)}
    return frozen, verified


def predict(metric_key):
    frozen, data_sources = verify_inputs()
    scans = pd.read_parquet(QUERY)
    pool = pd.read_parquet(POOL, columns=['smiles', 'mass']).sort_values(['mass', 'smiles'], kind='stable')
    masses = pool.mass.to_numpy(dtype=float)
    neutral = chem.neutral_mass(scans.precursor_mz, scans.adduct)
    targets = pd.Series(neutral).groupby(scans.molecule_id).median().rename('mass').to_dict()
    rows, details, logits = [], {}, {}
    model = load_bank()
    for mid, spectra in scans.groupby('molecule_id', sort=True):
        mass = targets[mid]
        assert np.isfinite(mass)
        width = 10
        for width in (10, 30):
            lower = masses.searchsorted(mass * (1 - width / 1e6), side='left')
            upper = masses.searchsorted(mass * (1 + width / 1e6), side='right')
            if upper > lower:
                break
        window = pool.iloc[lower:upper]
        info = {'molecule_id': mid, 'mass': mass, 'window_ppm': width, 'window_rows': len(window)}
        details[mid] = info
        if not len(window):
            continue
        singles, merged = view_items(spectra)
        logits[mid] = 0.5 * (model.logits(singles).mean(axis=0) + model.logits(merged).mean(axis=0))
        rows.extend((mid, s, (m/mass-1)*1e6) for s, m in window.itertuples(index=False, name=None))
    windows = pd.DataFrame(rows, columns=['query_raw_key', 'source_smiles', 'mass_error_ppm'])
    ranked = rank_windows(windows, logits, [25]) if len(windows) else windows.assign(fpnet_fz=[], fpnet_rank=[])
    ranked = ranked[ranked.fpnet_rank.notna()].copy()
    ranked['metric_key'] = ranked.source_smiles.map(metric_key)
    ranked = ranked.dropna(subset=['metric_key']).drop_duplicates(['query_raw_key', 'metric_key'])
    ranked['rank'] = ranked.groupby('query_raw_key').cumcount() + 1
    limited = ranked[ranked['rank'].le(25)].groupby('query_raw_key').source_smiles.agg(';'.join)
    csv_path = HERE / 'full1_pool_top25.csv'
    parquet_path = HERE / 'full1_pool_ranked.parquet'
    window_path = HERE / 'windows.json'
    limited.reindex(sorted(targets), fill_value='').rename_axis('molecule_id').rename('smiles').to_csv(csv_path)
    ranked.to_parquet(parquet_path, index=False)
    save(window_path, details)
    save(HERE / 'full1_freeze.json', {'name': 'MFSA local Full1 f.z + main pool', 'panel': frozen, 'sources': data_sources,
                                     'script_sha256': sha256(Path(__file__)), 'artifacts': {p.name: sha256(p) for p in
                                         [csv_path, parquet_path, window_path]}})
    print('Frozen Full1 control:', len(targets), 'queries,', len(ranked), 'ranked structures', flush=True)


def evaluate():
    freeze = read(HERE / 'full1_freeze.json')
    labels_path = MFSA / 'labels.json'
    cohort = read(MFSA / 'cohort_manifest.json')
    assert cohort['blind'] == freeze['panel'] and sha256(labels_path) == cohort['labels_sha256']
    assert freeze['script_sha256'] == sha256(Path(__file__))
    assert all(sha256(HERE / p) == h for p, h in freeze['artifacts'].items())
    final = pd.read_csv(HERE / 'full1_pool_top25.csv', keep_default_na=False).set_index('molecule_id')
    ranked = pd.read_parquet(HERE / 'full1_pool_ranked.parquet')
    labels = pd.read_json(labels_path).set_index('molecule_id')
    assert set(final.index) == set(labels.index) and final.index.is_unique
    module = scorer()
    for f in ('canonicalize_smiles_to_ik14', 'heavy_atom_composition'):
        module[f] = lru_cache(None)(module[f])
    results = {}
    for mid in final.index:
        q = labels.loc[[mid], ['smiles']].reset_index()
        results[mid] = module['score'](q, final.loc[[mid]].reset_index(), 'molecule_id')
    rr = pd.Series(results)
    correct = ranked[ranked.metric_key.eq(ranked.query_raw_key.map(labels.truth_metric_key))].set_index('query_raw_key')['rank']
    counts = ranked.groupby('query_raw_key').size().reindex(final.index, fill_value=0)
    tails_path = MFSA / 'exp19_full/tails.parquet'
    exp19 = read(tails_path.parent / 'freeze.json')
    assert exp19['panel'] == cohort['blind']['sha256'] and sha256(tails_path) == exp19['artifacts'][tails_path.name]
    tails = pd.read_parquet(tails_path)
    correct_tail = tails[tails.metric_key.eq(tails.molecule_id.map(labels.truth_metric_key))].drop_duplicates('molecule_id')
    hits = set(correct_tail.molecule_id)
    tail_hit = pd.Series(labels.index.isin(hits), index=labels.index)
    pairs = pd.DataFrame({'name': labels.name, 'main_pool_distinct_ranked': counts, 'full1_rank_untruncated': correct,
                          'full1_official_rr25': rr, 'exp19_contains_truth': tail_hit})
    assert set(pairs.index[pairs.exp19_contains_truth]) == hits
    pairs.loc[:, 'cohort'] = labels.category
    pairs.to_csv(HERE / 'full1_pool_evaluation.csv', index_label='molecule_id')
    windows = read(HERE / 'windows.json')
    result = {'name': freeze['name'], 'official_metric_sha256': sha256(METRIC), 'queries': len(rr), 'scored_queries': int(counts.gt(0).sum()),
              'widened_queries': sum(v['window_ppm'] == 30 and v['window_rows'] > 0 for v in windows.values()),
              'no_pool_candidate_queries': sum(v['window_rows'] == 0 for v in windows.values()),
              'median_unique': float(counts.median()), 'max_unique': int(counts.max()), 'top1': int(rr.eq(1).sum()),
              'top25': int(rr.gt(0).sum()), 'mrr25': float(rr.mean()), 'truth_in_ranked_pool': len(correct),
              'exp19_truth_proposals': len(hits), 'exp19_truth_proposals_also_full1_top25': len(hits & set(rr[rr.gt(0)].index)),
              'authentic_0531': False}
    save(HERE / 'full1_pool_results.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['predict', 'evaluate'])
    parser.add_argument('--repo', type=Path, required=True)
    args = parser.parse_args()
    assert rdBase.rdkitVersion == '2026.03.3'
    torch.set_num_threads(2)
    if args.phase == 'predict':
        sys.path.insert(0, str(args.repo / 'tools'))
        from metric_key import metric_key
        predict(lru_cache(None)(metric_key))
    else:
        evaluate()
