"""Retrospective one-slot DreaMS window ablation with external confirmation."""

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from run import HERE, PANELS, ROOT, cell44, digest, freeze_inputs, pool_setup, read, save, scorer


@lru_cache(None)
def formula(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return CalcMolFormula(mol) if mol is not None else None


def support(path):
    scored = pd.read_parquet(path, columns=['molecule_id', 'metric_key', 'score']).query('score > 0')
    scored = scored.groupby(['molecule_id', 'metric_key'], as_index=False).score.max()
    scored['high'] = scored.groupby('molecule_id').score.rank(method='max', ascending=False)
    return scored[scored.high.le(5)].groupby('molecule_id').metric_key.agg(set).to_dict()


def top_new(smiles, scores, present, key):
    order = np.argsort(-scores, kind='stable')
    if not len(order):
        return None, 'empty_window'
    distinct, start = set(), 0
    while start < len(order):
        ranked = {}
        stop = start
        while stop < len(order) and float(scores[order[start]]) - float(scores[order[stop]]) <= 1e-12:
            idx = int(order[stop])
            identity = key(str(smiles[idx]))
            if identity is not None and identity not in distinct:
                ranked.setdefault(identity, idx)
            if len(distinct) + len(ranked) > 5:
                return None, 'no_complete_top5_new_identity'
            stop += 1
        newcomers = [(identity, idx) for identity, idx in ranked.items() if identity not in present]
        if len(newcomers) > 1:
            return None, 'new_leader_tie'
        if newcomers:
            return newcomers[0], 'candidate'
        distinct.update(ranked)
        start = stop
    return None, 'no_complete_top5_new_identity'


def make_proposals(key):
    frozen = read(HERE / 'predictions.json')
    scope, _ = cell44()
    pool_setup(scope)
    proof = {}
    for panel, (_, source) in PANELS.items():
        stamps = frozen['panels'][panel]
        files = freeze_inputs(panel)
        assert all(digest(files[k]) == h for k, h in stamps['inputs'].items())
        efile = HERE / f'{panel}_embeddings.npz'
        dfile = HERE / f'{panel}_donors.json'
        assert digest(efile) == stamps['embed'] and digest(dfile) == stamps['donors']
        ice = ROOT / 'exp01/results/novel' / f'{panel}_ice_ranked.parquet'
        ref_ice, ref_isdb = support(ice), support(files['isdb'])
        query = pd.read_parquet(files['query'])
        source_lists = pd.read_csv(files['exp19'], keep_default_na=False, dtype=str).set_index('molecule_id')
        with np.load(efile, allow_pickle=False) as cache:
            scans = query.iloc[cache['input_rows']]
            assert scans.spectrum_id.astype(str).tolist() == cache['spectrum_ids'].tolist()
            z = scope['_bnorm'](cache['z'])
        groups = defaultdict(list)
        neutral = defaultdict(list)
        nmm = {}
        for i, r in enumerate(scans.itertuples(index=False)):
            mid = r.molecule_id
            mass = scope['_neutral'](float(r.precursor_mz), r.adduct)
            groups[mid].append(i)
            neutral[mid].append(mass if mass is not None else np.nan)
            if mass is not None and np.isfinite(mass):
                nmm.setdefault(mid, float(mass))
        original = {mid: scope['_bnorm'](z[rows].mean(0, keepdims=True))[0] for mid, rows in groups.items()}
        donors = read(dfile)
        scope['_neutm'] = neutral
        arms = {name: {} for name in ('actual', 'donor', 'mass')}
        for mid, row in source_lists.iterrows():
            existing = [s for s in row.smiles.split(';') if s]
            window = scope['_window'](mid)
            if len(existing) < 24 or not window:
                status = 'short_baseline' if len(existing) < 24 else 'empty_window'
                for proposals in arms.values():
                    proposals[mid] = {'status': status}
                continue
            present = {key(s) for s in existing}
            leader_formula = formula(existing[0])
            smiles = scope['_smis'][window]
            vectors = scope['_bnorm'](np.asarray(scope['_mv'][window], dtype=np.float32))
            delta = abs(scope['_pmass'][window] - nmm[mid]) / nmm[mid] * 1e6
            bonus = 0.1 * np.maximum(0, 1-delta/10)
            scores = {'actual': (vectors @ original[mid] / 6).astype(np.float64) + bonus,
                      'donor': (vectors @ original[donors[mid]['donor']] / 6).astype(np.float64) + bonus, 'mass': -delta}
            for arm, values in scores.items():
                selected, status = top_new(smiles, values, present, key)
                if selected is None:
                    arms[arm][mid] = {'status': status}
                    continue
                identity, idx = selected
                smi = str(smiles[idx])
                reference = [name for name, candidates in [('ISDB', ref_isdb), ('ICE', ref_ice)]
                             if identity in candidates.get(mid, set())]
                same = bool(leader_formula and formula(smi) == leader_formula)
                if same and reference:
                    status = 'place25'
                elif not same:
                    status = 'formula_disagrees_with_leader'
                else:
                    status = 'missing_external_top5'
                arms[arm][mid] = {'status': status, 'identity': identity, 'smiles': smi, 'corroboration': reference,
                                  'same_formula': same}
        path = HERE / f'{panel}_window_ablations.json'
        save(path, arms)
        proof[panel] = {'output': digest(path), 'exp19': digest(files['exp19']), 'isdb': digest(files['isdb']),
                        'ice': digest(ice), 'embeddings': digest(efile), 'donors': digest(dfile)}
        print(panel, {arm: sum(r['status'] == 'place25' for r in p.values()) for arm, p in arms.items()}, flush=True)
    save(HERE / 'window_freeze.json', {'protocol': digest(HERE / 'VENTANA.md'), 'script': digest(Path(__file__)),
                                      'original_predictions': digest(HERE / 'predictions.json'), 'panels': proof})


def evaluate():
    stamp = read(HERE / 'window_freeze.json')
    assert stamp['protocol'] == digest(HERE / 'VENTANA.md') and stamp['script'] == digest(Path(__file__))
    assert stamp['original_predictions'] == digest(HERE / 'predictions.json')
    module = scorer()
    for f in ('canonicalize_smiles_to_ik14', 'heavy_atom_composition'):
        module[f] = lru_cache(None)(module[f])
    metrics = {}
    for panel, (_, source) in PANELS.items():
        file = HERE / f'{panel}_window_ablations.json'
        spec = freeze_inputs(panel)
        assert digest(file) == stamp['panels'][panel]['output'] and digest(spec['exp19']) == stamp['panels'][panel]['exp19']
        baseline = pd.read_csv(spec['exp19'], keep_default_na=False, dtype=str).set_index('molecule_id')
        original = pd.read_csv(HERE / f'{panel}_paired.csv').query('policy == "published_actual"').set_index('molecule_id').exp19_rr
        labels = pd.read_json(source / 'labels.json').set_index('molecule_id')
        metrics[panel] = {}
        for name, changes in read(file).items():
            final = original.copy()
            accepted = [m for m, row in changes.items() if row['status'] == 'place25']
            for mid in accepted:
                row = changes[mid]
                current = [s for s in baseline.at[mid, 'smiles'].split(';') if s]
                output = ';'.join([*current[:24], row['smiles']])
                pred = pd.DataFrame({'molecule_id': [mid], 'smiles': [output]})
                final[mid] = module['score'](labels.loc[[mid], ['smiles']].reset_index(), pred, 'molecule_id')
            metrics[panel][name] = {'changes': len(accepted), 'rescued': labels.loc[original.eq(0) & final.gt(0)].name.tolist(),
                                    'lost': labels.loc[original.gt(0) & final.eq(0)].name.tolist(),
                                    'delta_mrr': float(np.mean(final-original)), 'queries': len(labels)}
    save(HERE / 'window_results.json', metrics)
    print(metrics, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['freeze', 'evaluate'])
    parser.add_argument('--repo', required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / 'tools'))
    from metric_key import metric_key

    if args.phase == 'freeze':
        make_proposals(lru_cache(None)(metric_key))
    else:
        evaluate()
