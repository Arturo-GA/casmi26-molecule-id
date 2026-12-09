"""Retrospective sensitivity of keeping complete MESSAR groups in three tail slots."""

from functools import lru_cache

import numpy as np
import pandas as pd

from case import HERE, PANELS, digest, read, save, scorer


def choose(candidates, arm):
    order = sorted((r for r in candidates if r[arm][1] >= 2), key=lambda r: -r[arm][0])
    result = []
    for row in order:
        if sum(other[arm][0] >= row[arm][0] - 1e-12 for other in order) > 3:
            break
        result.append(row['smiles'])
    return result


if __name__ == '__main__':
    final_dir = HERE / 'final'
    freeze = read(final_dir / 'freeze.json')['panels']
    scoring = scorer()
    for f in ('canonicalize_smiles_to_ik14', 'heavy_atom_composition'):
        scoring[f] = lru_cache(None)(scoring[f])
    metrics = {}
    for panel, (replay, source) in PANELS.items():
        file = final_dir / f'{panel}_blind.json'
        assert freeze[panel]['output'] == digest(file)
        labels = pd.read_json(source / 'labels.json').set_index('molecule_id')
        base = pd.read_csv(replay / 'replay_ranked.csv', keep_default_na=False).set_index('molecule_id').smiles
        primary = pd.read_csv(final_dir / f'{panel}_paired.csv')
        before = primary[primary.arm.eq('actual')].set_index('molecule_id').before
        candidates = read(file)
        metrics[panel] = {}
        for arm in ('actual', 'donor'):
            final = before.copy()
            changed = []
            for mid, row in candidates.items():
                added = choose(row['candidates'], arm)
                if not added:
                    continue
                keep = [entry for entry in base[mid].split(';') if entry][:25-len(added)]
                truth = labels.loc[[mid], ['smiles']].reset_index()
                predicted = pd.DataFrame({'molecule_id': [mid], 'smiles': [';'.join([*keep, *added])]})
                final[mid] = scoring['score'](truth, predicted, 'molecule_id')
                changed.append(mid)
            metrics[panel][arm] = {'changes': len(changed), 'delta_mrr': float(np.mean(final-before)),
                                   'rescued': {labels.at[mid, 'name']: round(1/final[mid])
                                               for mid in before.index[before.eq(0) & final.gt(0)]},
                                   'lost': [labels.at[mid, 'name'] for mid in before.index[before.gt(0) & final.eq(0)]]}
    save(HERE / 'tail3_retro.json', metrics)
