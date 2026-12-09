"""Frozen CPU test of orthogonal cross-polarity coverage and one-slot selection."""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import rdBase


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SIM = ROOT / 'exp01/results'
RUNTIME = ROOT / 'exp17/competition_candidate/runtime'
sys.path.insert(0, str(RUNTIME))
from sim_core import Catalogue, make_queries, rank_catalogue


FIELDS = ['precursor_mz', 'adduct', 'ms2_mzs', 'ms2_normalized_intensities']
PANELS = {
    'rypar': (ROOT / 'exp03/panel', ROOT / 'exp03/base531/results'),
    'ciead': (ROOT / 'exp03/panel/ciead', ROOT / 'exp03/base531/ciead/results'),
    'myco': (ROOT / 'exp07/myco_panel', ROOT / 'exp07/base531/results'),
}


def digest(path):
    with path.open('rb') as file:
        return file_digest(file, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def public_id(raw):
    return 'EV_' + sha256(('enveda_natural_examples|' + raw).encode()).hexdigest()[:24]


def query_views(frame):
    rows = frame.rename(columns={'molecule_id': 'inchikey14'}).assign(normalized_smiles=None)
    return make_queries(rows.to_dict('records'), RUNTIME)[0]


def bank(mode):
    path = ROOT / 'exp01/data' / f'lotus_{mode}'
    def array(name):
        return np.load(path / f'{name}.npy', mmap_mode='r', allow_pickle=False)
    smiles = pd.read_parquet(path / 'identities.parquet', columns=['smiles']).smiles.tolist()
    return Catalogue(array('mass'), smiles, array('offset'), array('mz'), array('weight'))


def ranks(frame, key):
    frame = frame.loc[frame.score.gt(0)].copy()
    if 'metric_key' not in frame:
        frame['metric_key'] = frame.smiles.map(key)
    frame = frame.dropna(subset=['metric_key']).sort_values(['score', 'smiles'], ascending=[False, True])
    frame = frame.drop_duplicates(['molecule_id', 'metric_key'])
    frame['rank'] = frame.groupby('molecule_id').score.rank(method='max', ascending=False).astype(int)
    return {(r.molecule_id, r.metric_key): (r.rank, r.smiles) for r in frame.itertuples(index=False)}


def per_view(queries, sources, key):
    raw = []
    rank_catalogue(queries, sources, raw.append)
    frame = pd.DataFrame(raw, columns=['molecule_id', 'smiles', 'mode', 'score'])
    return {mode: ranks(frame.loc[frame['mode'].eq(mode)], key) for mode in sources}


def shuffled_negative(dual):
    ordered = sorted(dual, key=lambda mid: (dual[mid][0], mid))
    return {mid: (dual[mid][0], {'neg': [(mz + dual[mid][0] - dual[donor][0], weight)
              for mz, weight in dual[donor][1]['neg']]})
            for mid, donor in zip(ordered, ordered[1:] + ordered[:1], strict=True)}


def historical(panel, source, key):
    if panel == 'enveda':
        frame = pd.read_parquet(SIM / f'np_{source}.parquet').rename(
            columns={'query_raw_key': 'molecule_id', 'source_smiles': 'smiles'})
        frame['molecule_id'] = frame.molecule_id.map(public_id)
    else:
        frame = pd.read_parquet(SIM / 'novel' / f'{panel}_{source}_ranked.parquet')
    return ranks(frame, key)


def support(predicted, negative, limit):
    ice, lotus = predicted['ice_pos'], predicted['isdb_aggregate']
    return {pair for pair in ice.keys() & negative.keys() & lotus.keys()
            if max(ice[pair][0], negative[pair][0], lotus[pair][0]) <= limit}


def select(predicted, negative, original):
    candidates = {}
    ice, lotus = predicted['ice_pos'], predicted['isdb_aggregate']
    for mid, identity in sorted(support(predicted, negative, 5)):
        if identity in original.get(mid, []):
            continue
        pair = mid, identity
        value = 1 / (10 + ice[pair][0]) + 1 / (10 + negative[pair][0])
        candidates.setdefault(mid, []).append((value, identity, lotus[pair][1]))
    result = {}
    for mid, found in candidates.items():
        leader = max(row[0] for row in found)
        same = [row for row in found if row[0] == leader]
        if len(same) == 1:
            result[mid] = {'identity': same[0][1], 'smiles': same[0][2]}
    return result


def score_scope(truth, predicted):
    pairs = set(truth.items())
    pos, neg, lotus, ice = (predicted[name] for name in ('pos', 'neg', 'isdb_aggregate', 'ice_pos'))
    both = pairs & pos.keys() & neg.keys()
    counts = {'n': len(truth), 'positive_isdb25': sum(pos[p][0] <= 25 for p in pairs & pos.keys()),
              'negative_isdb25': sum(neg[p][0] <= 25 for p in pairs & neg.keys()),
              'isdb_both_positive_any_rank': len(both),
              'isdb_both_top25': sum(max(pos[p][0], neg[p][0]) <= 25 for p in both),
              'isdb_both_top5': sum(max(pos[p][0], neg[p][0]) <= 5 for p in both),
              'isdb_aggregate_top25': sum(lotus[p][0] <= 25 for p in pairs & lotus.keys()),
              'ice_pos_and_isdb_neg_top25': sum(max(ice[p][0], neg[p][0]) <= 25 for p in pairs & ice.keys() & neg.keys()),
              'triple_top25': len(pairs & support(predicted, neg, 25)),
              'triple_top5': len(pairs & support(predicted, neg, 5))}
    return counts


def execute(panel, frame, sources, key, folder=None, base_dir=None):
    original = {}
    if base_dir:
        query = folder / 'blind/casmi_blind_panel.parquet'
        control = base_dir / 'replay_ranked.csv'
        audit = read(base_dir / 'replay_audit.json')
        if digest(query) != audit['query_sha'] or digest(control) != audit['final_sha']:
            raise ValueError('Mismatched replay')
        baseline = pd.read_csv(control, keep_default_na=False, dtype=str)
        original = {m: [key(s) for s in line.split(';') if s.strip()] for m, line in baseline.itertuples(index=False)}
        if set(original) != set(frame.molecule_id) or any(len(v) > 25 for v in original.values()):
            raise ValueError('Invalid control panel')
    views = query_views(frame)
    dual = {mid: view for mid, view in views.items() if {'pos', 'neg'} <= set(view[1]) and np.isfinite(view[0])}
    predicted = per_view(dual, sources, key)
    predicted.update({'ice_pos': historical(panel, 'ice', key), 'isdb_aggregate': historical(panel, 'lotus', key)})
    donor = per_view(shuffled_negative(dual), {'neg': sources['neg']}, key)['neg']
    arms = {'cross_polarity': select(predicted, predicted['neg'], original), 'negative_donor': select(predicted, donor, original)}
    output = HERE / f'{panel}_blind.json'
    output.write_text(json.dumps({'dual': sorted(dual), 'arms': arms}, indent=2) + '\n', encoding='utf-8')
    return original, dual, predicted, arms, digest(output)


def paired(truth, original, arms):
    outcomes = {}
    for arm, changes in arms.items():
        counts, deltas, correct = Counter(), [], []
        for mid, identity in truth.items():
            before = original[mid]
            after = before[:24] + [changes[mid]['identity']] if mid in changes else before
            rr0 = 1 / (1 + before.index(identity)) if identity in before else 0
            rr1 = 1 / (1 + after.index(identity)) if identity in after else 0
            deltas.append(rr1 - rr0)
            counts.update({'changes': mid in changes, 'rescued': rr0 == 0 and rr1 > 0, 'lost': rr0 > 0 and rr1 == 0})
            if rr0 == 0 and rr1 > 0:
                correct.append(mid)
        outcomes[arm] = {**counts, 'delta_mrr': float(np.mean(deltas)), 'rescued_ids': correct}
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    args = parser.parse_args()
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Use RDKit 2026.03.3')
    sys.path.insert(0, str(args.repo / 'tools'))
    from metric_key import metric_key

    key = lru_cache(None)(metric_key)
    sources = {mode: bank(mode) for mode in ('pos', 'neg')}
    manifest = read(ROOT / 'exp01/competition_candidate/isdb_manifest.json')['index_sha256']
    if any(digest(ROOT / 'exp01/data' / file) != expected for file, expected in manifest.items()):
        raise ValueError('ISDB index hash mismatch')
    out = {'protocol_sha': digest(HERE / 'PROTOCOL.md'), 'panels': {}}
    blind = {}
    for panel, (folder, base_dir) in PANELS.items():
        path = folder / 'blind/casmi_blind_panel.parquet'
        scans = pd.read_parquet(path, columns=['molecule_id', *FIELDS])
        blind[panel] = execute(panel, scans, sources, key, folder, base_dir)
        print('Frozen', panel, len(blind[panel][1]), flush=True)
    file = args.repo / 'data/train.parquet'
    frame = pq.read_table(file, columns=['inchikey14', *FIELDS],
                          filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
    frame['molecule_id'] = frame.inchikey14.map(public_id)
    blind['enveda'] = execute('enveda', frame[['molecule_id', *FIELDS]], sources, key)
    print('Frozen enveda', len(blind['enveda'][1]), flush=True)
    for panel, (original, dual, predicted, arms, output_hash) in blind.items():
        if panel == 'enveda':
            label_frame = pd.read_parquet(SIM / 'np_queries.parquet', columns=['query_raw_key', 'truth_smiles'])
            truth = {public_id(raw): key(s) for raw, s in label_frame.itertuples(index=False, name=None)}
            raw_dual = [raw for raw in frame.inchikey14.unique() if public_id(raw) in dual]
            refs = pq.read_table(file, columns=['inchikey14', 'adduct'], filters=[
                ('ingest_lib', '!=', 'enveda-np-examples'), ('inchikey14', 'in', raw_dual)]).to_pandas()
            readouts = refs.groupby('inchikey14').adduct.agg(set)
            result = {'with_other_train_reference_both_adducts': int(readouts.map(lambda v: {'[M+H]+', '[M-H]-'} <= v).sum()),
                      'replay': 'not_available', 'cross_correct': {a: sum(p['identity'] == truth[mid] for mid, p in values.items())
                          for a, values in arms.items()}}
        else:
            labels = pd.read_json(PANELS[panel][0] / 'labels.json')
            truth = dict(zip(labels.molecule_id, labels.truth_metric_key, strict=True))
            missed = {mid: k for mid, k in truth.items() if k not in original[mid]}
            result = {'base_misses': len(missed), 'dual_and_base_missing': score_scope(
                      {mid: truth[mid] for mid in missed.keys() & dual.keys()}, predicted),
                      'paired': paired(truth, original, arms)}
            names = labels.set_index('molecule_id').name.to_dict()
            for stats in result['paired'].values():
                stats['rescued_names'] = [names[mid] for mid in stats['rescued_ids']]
        result.update({'identities': len(truth), 'blind_sha256': output_hash,
                       'all_dual': score_scope({mid: truth[mid] for mid in dual}, predicted),
                       'arm_proposals': {a: len(v) for a, v in arms.items()}})
        out['panels'][panel] = result
        print(panel, result, flush=True)
    (HERE / 'coverage.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
