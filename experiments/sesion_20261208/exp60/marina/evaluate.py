"""Evaluate sealed MARINA predictions and audit supervised identity exposure."""

import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import Descriptors

from download import ASSETS, HERE, ROOT
from model import digest, fingerprints, read
from run import OUTPUT, PANELS, save


ARMS = ('real', 'donor_ranking')


@lru_cache(None)
def composition(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Counter(atom.GetAtomicNum() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1) if mol else None


class Exposure:
    def __init__(self, metric_key):
        self.key = metric_key
        self.canonical, _ = fingerprints()
        catalog = pd.read_parquet(ASSETS / 'retrieval.parquet')
        self.smiles = catalog.smiles.to_numpy()
        self.mass = np.array(read(ASSETS / 'mw_index.json'), dtype=float)
        self.indices = np.argsort(self.mass, kind='stable')
        self.sorted_mass = self.mass[self.indices]
        self.exact = dict(zip(self.smiles, catalog.idx, strict=True))
        train = pd.read_parquet(ASSETS / 'structures.parquet', columns=['split', 'smiles'])
        assert train.smiles.is_unique and train.smiles.isin(self.exact).all()
        assert train.split.value_counts().to_dict() == {'train': 441_003, 'val': 24_500, 'test': 24_500}
        self.split = {self.exact[s]: split for s, split in train[['smiles', 'split']].itertuples(index=False, name=None)}

    def where(self, correct, smiles):
        normalized = self.canonical(smiles)
        exact = self.exact.get(normalized)
        found = []
        if exact is not None and self.key(normalized) == correct and composition(normalized) == composition(smiles):
            found.append(exact)
        if exact is None or self.split.get(exact) != 'train':
            mol = Chem.MolFromSmiles(smiles)
            target = Descriptors.ExactMolWt(mol)
            start, stop = self.sorted_mass.searchsorted([target*(1-1e-5), target*(1+1e-5)])
            expected = composition(smiles)
            for idx in self.indices[start:stop]:
                variant = self.smiles[idx]
                if idx not in found and composition(variant) == expected and self.key(variant) == correct:
                    found.append(int(idx))
        memberships = {self.split.get(idx, 'retrieval_only') for idx in found}
        group = next((name for name in ('train', 'val', 'test', 'retrieval_only') if name in memberships), 'not_located')
        return group, sorted(found), sorted(memberships)


def metrics(frame, before, rank, applied=None):
    result = {'n': len(frame), 'top1': int(rank.eq(1).sum()), 'top25': int(rank.gt(0).sum()),
              'mrr25': float(rank.map(lambda r: 1/r if r else 0).mean()) if len(rank) else None,
              'rescues': int((before.eq(0) & rank.gt(0)).sum()), 'losses': int((before.gt(0) & rank.eq(0)).sum())}
    result['delta_mrr25'] = (round(result['mrr25'] - before.map(lambda r: 1/r if r else 0).mean(), 12)
                             if len(rank) else None)
    if applied is not None:
        result.update(insertions=int(applied.sum()), displaced_truths=frame.loc[before.gt(0) & rank.eq(0), 'name'].tolist(),
                      rescued_names=frame.loc[before.eq(0) & rank.gt(0), 'name'].tolist())
    return result


def previous(panel):
    if panel == 'mfsa':
        path = ROOT / 'exp29/local_control/full1_pool_evaluation.csv'
        base = pd.read_csv(path).set_index('molecule_id').full1_official_rr25.map(lambda r: round(1/r) if r else 0)
        expected = read(path.with_name('full1_pool_results.json'))['mrr25']
    else:
        path = ROOT / f'exp23/{panel}_pairs.csv'
        pairs = pd.read_csv(path)
        base = pairs.loc[pairs.policy.eq('ice_tail')].set_index('molecule_id').final_rank
        expected = read(path.with_name(f'{panel}_official.json'))['policies']['ice_tail']['mrr']
    assert np.isclose(base.map(lambda r: 1/r if r else 0).mean(), expected)
    return base


def official_rank(scorer, labels, mid, smiles):
    if not smiles:
        return 0
    test = pd.DataFrame({'molecule_id': [mid], 'smiles': [';'.join(smiles)]})
    rr = scorer(labels.loc[[mid], ['smiles']].reset_index(), test, 'molecule_id')
    return round(1 / rr) if rr else 0


def run(metric_key):
    sys.path.insert(0, str(ROOT / 'exp15'))
    from audit_lists import scorer

    freeze_path = OUTPUT / 'freeze.json'
    receipt = read(freeze_path)
    assert receipt['code'] == digest(HERE / 'run.py') and receipt['protocol'] == digest(HERE / 'PROTOCOL.md')
    assert receipt['model_adapter'] == digest(HERE / 'model.py')
    assert all(digest(ROOT / p) == h for p, h in receipt['input'].items())
    assert all(digest(OUTPUT / p) == h for p, h in receipt['output'].items())
    scope = scorer()
    for field in ('canonicalize_smiles_to_ik14', 'heavy_atom_composition'):
        scope[field] = lru_cache(None)(scope[field])
    official = scope['score']
    exposure = Exposure(metric_key)
    report = {}
    for panel, folder in PANELS.items():
        labels = pd.read_json(ROOT / folder / 'labels.json').set_index('molecule_id')
        pack = read(OUTPUT / f'{panel}_blind.json')
        source = pack['queries']
        base = previous(panel)
        assert set(source) == set(labels.index) == set(base.index)
        records = []
        for mid, record in source.items():
            correct = labels.at[mid, 'truth_metric_key']
            assertions = {'name': labels.at[mid, 'name'], 'id': mid, 'base_rank': int(base[mid]),
                          'donor_available': bool(record['donor']), 'eligible_msms': bool(record['spectra'])}
            exp, ids, partitions = exposure.where(correct, labels.at[mid, 'smiles'])
            assertions.update(exposure=exp, marina_ids=ids, all_splits=partitions)
            for arm in ARMS:
                outcome = record[arm]
                proposed = outcome['added'] if outcome else None
                assertions.update({f'{arm}_inserted': bool(proposed), f'{arm}_rank': int(base[mid]),
                                   f'{arm}_pure_rank': 0, f'{arm}_new': proposed['metric_key'] if proposed else None})
                if proposed:
                    assert proposed['metric_key'] not in record['keys']
                    changed = [*record['original'][:24], proposed['smiles']]
                    index = 25 if len(changed) == 25 else len(changed)
                    if proposed['metric_key'] == correct or base[mid] == 25:
                        measured = official_rank(official, labels, mid, changed)
                        assert measured in (0, index)
                        assertions[f'{arm}_rank'] = measured
                if outcome:
                    ranked = outcome['top25']
                    if correct in {item['metric_key'] for item in ranked}:
                        assertions[f'{arm}_pure_rank'] = official_rank(official, labels, mid, [item['smiles'] for item in ranked])
            records.append(assertions)
        data = pd.DataFrame(records)
        data.to_csv(OUTPUT / f'{panel}_paired.csv', index=False)
        report[panel] = {'read_labels_after_freeze': digest(ROOT / folder / 'labels.json'),
                         'unmapped_dreams_rows': pack['unmapped_dreams_rows'],
                         'views': int(data.eligible_msms.sum()), 'donor_available': int(data.donor_available.sum()),
                         'exposure_counts': data.exposure.value_counts().to_dict(), 'cohorts': {}}
        cohorts = {'all': data, 'matched_donor_only': data[data.donor_available],
                   'train_identity': data[data.exposure.eq('train')],
                   'outside_train_identity': data[data.exposure.ne('train')],
                   'outside_train_with_donor': data[data.exposure.ne('train') & data.donor_available]}
        for tag, frame in cohorts.items():
            stats = {'base': metrics(frame, frame.base_rank, frame.base_rank)}
            for arm in ARMS:
                stats[arm] = metrics(frame, frame.base_rank, frame[f'{arm}_rank'], frame[f'{arm}_inserted'])
                pure = frame[frame.eligible_msms] if arm == 'real' else frame[frame.donor_available]
                stats[f'{arm}_pure'] = metrics(pure, pure.base_rank, pure[f'{arm}_pure_rank'])
            report[panel]['cohorts'][tag] = stats
        print(panel, 'exposure', report[panel]['exposure_counts'], 'all policies', report[panel]['cohorts']['all'], flush=True)
    save(OUTPUT / 'evaluation.json', {'freeze_sha256': digest(freeze_path), 'panels': report})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / 'tools'))
    from metric_key import metric_key

    assert rdBase.rdkitVersion == '2026.03.3'
    RDLogger.DisableLog('rdApp.*')
    run(lru_cache(None)(metric_key))
