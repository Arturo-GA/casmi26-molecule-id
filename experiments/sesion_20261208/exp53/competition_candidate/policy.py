"""Adapter around the unchanged public FRNet head definitions."""

from functools import lru_cache
import csv

import numpy as np


def read_lists(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ['molecule_id', 'smiles']:
            raise ValueError('Unexpected candidate list schema')
        rows = list(reader)
    indexed = {row['molecule_id']: row['smiles'] for row in rows}
    if len(indexed) != len(rows):
        raise ValueError('Repeated query identifier')
    return indexed


def split(smiles):
    return [s for s in smiles.split(';') if s]


def supports(library_table):
    return library_table.groupby('molecule_id').library_max.max().fillna(0.).to_dict()


def protection(mid, smiles, earlier, library_max, key):
    first = split(smiles)
    old = split(earlier[mid])
    return bool(library_max.get(mid, 0.) >= .8 or (first and old and key(first[0]) != key(old[0])))


def scorer(scope, feature_extractor, models):
    def evaluate(smiles, views):
        out = []
        for j in range(0, len(smiles), 8):
            values, _, _ = scope['_f3_score_list'](feature_extractor, models, views, smiles[j:j + 8])
            out.extend(float(v) if np.isfinite(v) else None for v in values[0])
        return out
    return evaluate


def decision(scope, cfg, smiles, views, docs, score, key):
    entries = split(smiles)
    keys = [key(s) for s in entries]
    top = keys[:9]
    if len(top) < 2 or not all(top) or len(set(top)) != len(top):
        return None, 0
    new, count = scope['head_from_views'](keys, entries[:9], views, docs, np.asarray(cfg['coef']), cfg['options'], score)
    return new[0] if new != keys else None, count


def promoted(smiles, chosen, key):
    if not chosen:
        return smiles
    entries = split(smiles)
    winner = next(s for s in entries if key(s) == chosen)
    return ';'.join([winner] + [s for s in entries if key(s) != chosen])


def apply_rows(rows, previous, library_max, spectra, scope, cfg, docs, score, identity, deadline):
    from time import time
    key = lru_cache(None)(identity)
    output = rows.copy()
    changed, scored, protected = [], 0, 0
    if set(previous) != set(rows):
        raise ValueError('Pre-neighbor snapshot has different queries')
    for mid, row in rows.items():
        if time() >= deadline:
            raise TimeoutError('Abstained before any CSV replacement')
        if protection(mid, row, previous, library_max, key):
            protected += 1
            continue
        chosen, calls = decision(scope, cfg, row, spectra.get(mid, []), docs, score, key)
        scored += calls
        if chosen:
            output[mid] = promoted(row, chosen, key)
            changed.append(mid)
    return output, {'rows': len(rows), 'protected': protected, 'changes': len(changed),
                    'changed_ids': changed, 'fragment_scored': scored}
