"""Score frozen regioisomer windows with observed and matched donor FPNet logits."""

from functools import lru_cache
from math import log
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from generate import HERE, OUT, PANELS, ROOT, digest, dump, load, read_sources

sys.path.insert(0, str(ROOT / 'baseline'))
import score_fpnet as fpnet


EPS = 1e-5
CATALOGUE = ROOT / 'research_wide/catalogue_inputs'


def load_logits(panel, blind, scans):
    external = ROOT / 'exp37' / f'{panel}_logits.npz'
    inputs = {'query': digest(blind), 'weights': digest(fpnet.CHECKPOINT), 'bits': digest(fpnet.BITS)}
    if external.exists():
        receipt = load(external.with_suffix('.json'))
        assert receipt['deps'] == inputs and digest(external) == receipt['output']
        with np.load(external, allow_pickle=False) as matrix:
            result = dict(zip(matrix['ids'], matrix['values'], strict=True))
        return result, {'file': external.relative_to(ROOT).as_posix(), 'sha256': receipt['output'], 'inputs': inputs}
    path = OUT / f'{panel}_logits.npz'
    stamp = path.with_suffix('.json')
    if not path.exists():
        bank = fpnet.load_bank()
        result = {}
        for mid, group in scans.groupby('molecule_id', sort=True):
            single, merged = fpnet.view_items(group)
            result[mid] = 0.5 * (bank.logits(single).mean(axis=0) + bank.logits(merged).mean(axis=0))
        np.savez_compressed(path, ids=list(result), values=np.stack(list(result.values())))
        dump(stamp, {'deps': inputs, 'sha256': digest(path)})
    prior = load(stamp)
    assert prior == {'deps': inputs, 'sha256': digest(path)}
    with np.load(path, allow_pickle=False) as matrix:
        result = dict(zip(matrix['ids'], matrix['values'], strict=True))
    return result, {'file': path.relative_to(ROOT).as_posix(), 'sha256': prior['sha256'], 'inputs': inputs}


def donors(scans):
    masses = fpnet.chem.neutral_mass(scans.precursor_mz, scans.adduct)
    rows = scans.assign(neutral=masses).groupby('molecule_id', sort=True)
    groups = {mid: (tuple(sorted(set(items.ionization_mode))), float(items.neutral.median())) for mid, items in rows}
    result = {}
    for mid, (modes, mass) in groups.items():
        near = [(abs(log(other_mass / mass)), other) for other, (other_modes, other_mass) in groups.items()
                if other != mid and modes == other_modes and np.isfinite(other_mass) and np.isfinite(mass)
                and min(other_mass, mass) > 0 and abs(other_mass - mass) >= 0.03]
        result[mid] = min(near)[1] if near else None
    return result


def fingerprint_scorer(bits):
    @lru_cache(maxsize=15_000)
    def indexes(smiles):
        standard = fpnet.chem.standardize_smiles(smiles)
        vector = fpnet.chem.raw_fingerprint(standard) if standard else None
        return np.flatnonzero(vector[bits]) if vector is not None else None

    def score(smiles, logits):
        used = indexes(smiles)
        return float(logits[used].sum(dtype=np.float64)) if logits is not None and used is not None else None

    return score


class PubChem:
    def __init__(self):
        self.keys = np.load(CATALOGUE / 'pc_ik14.npy', mmap_mode='r', allow_pickle=False)
        self.masses = np.load(CATALOGUE / 'casmi26-pubchem-tier/pc_mass.npy', mmap_mode='r', allow_pickle=False)
        self.metadata = load(CATALOGUE / 'tier_match.json')
        assert len(self.keys) == len(self.masses) == self.metadata['tier_rows'] and self.keys.dtype == np.dtype('S14')

    @lru_cache(maxsize=4000)
    def window(self, mass):
        lo, hi = self.masses.searchsorted([mass * 0.99999, mass * 1.00001])
        return set(map(bytes, self.keys[lo:hi]))

    def found(self, key, item):
        known = self.window(round(item['mass'], 7))
        return any(text.encode('ascii') in known for text in [key, *item['aliases']])


def better(value, parents):
    return value is not None and parents is not None and value > parents + EPS


def decision(items, arm, parent):
    channel = 'donor' if arm in {'donor', 'donor_spectral'} else 'real'
    if arm in {'spectral', 'donor_spectral'}:
        eligible = [(key, 0, row[channel]) for key, row in items.items() if better(row[channel], parent)]
    elif arm == 'parents_only':
        eligible = [(key, len(row['parents']), None) for key, row in items.items() if len(row['parents']) >= 2]
    else:
        eligible = [(key, len(row['parents']), row[channel]) for key, row in items.items()
                    if len(row['parents']) >= 2 or better(row[channel], parent)]
    if not eligible:
        return None, 0, 0
    max_support = max(row[1] for row in eligible)
    group = [(key, fz) for key, count, fz in eligible if count == max_support]
    if any(fz is None for _, fz in group):
        tied = [key for key, _ in group]
    else:
        best_fz = max(fz for _, fz in group)
        tied = [key for key, fz in group if best_fz - fz <= EPS]
    return tied[0] if len(tied) == 1 else None, len(eligible), len(tied)


def panel_scores(queries, logits, donor_for, scorer, pubchem):
    for mid, row in queries.items():
        donor_id = donor_for[mid]
        observed = logits.get(mid)
        donor = logits.get(donor_id)
        parent_fs = {arm: [scorer(parent['smiles'], spectrum) for parent in row['parents']]
                     for arm, spectrum in [('real', observed), ('donor', donor)]}
        best_parent = {arm: max(values) if values and all(value is not None for value in values) else None
                       for arm, values in parent_fs.items()}
        remaining = {}
        base = set(row['base'])
        exp19 = set(row['exp19_keys'])
        for key, item in row['products'].items():
            item['in_pubchem_snapshot'] = pubchem.found(key, item)
            item['in_top25'] = key in base
            item['in_exp19'] = key in exp19
            item['real'] = scorer(item['smiles'], observed)
            item['donor'] = scorer(item['smiles'], donor)
            if key not in base:
                remaining[key] = item
        row['best_fz_parent'] = best_parent
        row['donor_id'] = donor_id
        row['actions'] = {}
        for arm in ('real', 'donor', 'parents_only', 'spectral', 'donor_spectral'):
            channel = 'donor' if arm.startswith('donor') else 'real'
            winner, eligible, tied = decision(remaining, arm, best_parent[channel]) if channel != 'donor' or donor_id else (None, 0, 0)
            row['actions'][arm] = {'key': winner, 'eligible': eligible, 'tied_best': tied}
    return queries


def verify_generation():
    manifest = load(OUT / 'generation_freeze.json')
    assert all(digest(ROOT / name) == expected for name, expected in manifest['inputs'].items())
    assert all(digest(HERE / name) == expected for name, expected in manifest['code'].items())
    return manifest


def run():
    start = perf_counter()
    torch.set_num_threads(4)
    frozen = verify_generation()
    bits = np.load(fpnet.BITS, allow_pickle=False)
    scorer = fingerprint_scorer(bits)
    pubchem = PubChem()
    snapshots = [CATALOGUE / 'pc_ik14.npy', CATALOGUE / 'casmi26-pubchem-tier/pc_mass.npy', CATALOGUE / 'tier_match.json']
    receipt = {path.relative_to(ROOT).as_posix(): digest(path) for path in snapshots}
    artifacts, checks = {}, {}
    for panel, expected in frozen['generated'].items():
        path = OUT / f'{panel}_generated.json'
        assert digest(path) == expected
        blind, _, _ = read_sources(panel)
        scans = pd.read_parquet(blind)
        logits, stamp = load_logits(panel, blind, scans)
        checks[panel] = stamp
        assert set(logits) == set(scans.molecule_id) and np.isfinite(np.stack(list(logits.values()))).all()
        ranked = panel_scores(load(path), logits, donors(scans), scorer, pubchem)
        target = OUT / f'{panel}_scored.json'
        dump(target, ranked)
        artifacts[panel] = digest(target)
        print(panel, {arm: sum(bool(row['actions'][arm]['key']) for row in ranked.values())
                      for arm in next(iter(ranked.values()))['actions']}, flush=True)
    dump(OUT / 'prediction_freeze.json', {'generated': digest(OUT / 'generation_freeze.json'), 'source_logits': checks,
         'pubchem': receipt, 'scored': artifacts, 'seconds': perf_counter() - start})


if __name__ == '__main__':
    run()
