"""Freeze blind Full1/PubChem lists and test the frozen Atlas rule on those lists."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from blind_pc_fetch import CONTROL, HERE, OUT, PROTOCOL, ROOT, read, save, sha


os.environ.setdefault('NUMBA_CACHE_DIR', str(HERE / 'numba_cache'))
sys.path.insert(0, str(ROOT / 'exp61'))
import rank_atlas as atlas
from prepare import ADDUCT, PROTON, formula, key


names = ('core_pubchem', 'all_pubchem_and_main_pool')


def initialize():
    global fp
    fp = atlas.fingerprints.fingerprint_scorer(np.load(atlas.fingerprints.fpnet.BITS))
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')


def rank_window(task):
    mid, embedding, catalog, pool = task
    unique = {}
    for _, _, smiles in [*catalog, *pool]:
        if smiles not in unique:
            ident = key(smiles)
            score = fp(smiles, embedding) if ident else None
            unique[smiles] = (ident, score)
    ranked = {}
    for config, candidates in zip(names, ([r for r in catalog if r[0] == 'core'], [*catalog, *pool]), strict=True):
        seen = {}
        for source, source_row, smiles in candidates:
            ident, score = unique[smiles]
            if score is not None and (ident not in seen or score > seen[ident][0]):
                seen[ident] = (score, source, int(source_row), smiles)
        ordered = sorted(seen.items(), key=lambda row: (-row[1][0], row[1][1], row[1][2], row[0]))
        limit = min(len(ordered), 25)
        if limit < len(ordered):
            while limit and ordered[limit][1][0] == ordered[limit-1][1][0]:
                limit -= 1
        ranked[config] = {'scored_connectivities': len(ordered), 'ordered': ordered, 'cutoff_count': limit}
    return mid, ranked


def catalogue_rank(logits):
    catalogue = OUT / 'catalogue.parquet'
    check = read(OUT / 'catalogue_freeze.json')
    assert check['protocol_sha256'] == sha(PROTOCOL) and sha(catalogue) == check['catalogue_sha256']
    main_path = CONTROL / 'full1_pool_ranked.parquet'
    receipt = read(CONTROL / 'full1_freeze.json')
    assert sha(main_path) == receipt['artifacts'][main_path.name]
    frame = pd.read_parquet(catalogue, columns=['molecule_id', 'source', 'source_row', 'smiles'])
    groups = {mid: list(group[['source', 'source_row', 'smiles']].itertuples(index=False, name=None))
              for mid, group in frame.groupby('molecule_id')}
    main = pd.read_parquet(main_path, columns=['query_raw_key', 'rank', 'source_smiles'])
    main = main.rename(columns={'query_raw_key': 'molecule_id', 'source_smiles': 'smiles'}).assign(source='main_pool')
    main = {mid: list(group[['source', 'rank', 'smiles']].itertuples(index=False, name=None))
            for mid, group in main.groupby('molecule_id')}
    assert set(logits) == set(groups)
    tasks = [(mid, logits[mid], groups[mid], main.get(mid, [])) for mid in sorted(groups)]
    with ProcessPoolExecutor(max_workers=6, initializer=initialize) as pool:
        for index, (mid, grouped) in enumerate(pool.map(rank_window, tasks), 1):
            save(OUT / f'full1_{mid}.json', grouped)
            print(f'{index}/{len(tasks)} Full1 catalogue rankings', flush=True)


def atlas_cases():
    results = {}
    for run, freeze, subfolder in (('exp61', 'extended_freeze.json', 'extended'),
                                  ('exp62', 'prediction_freeze.json', 'blind')):
        directory = ROOT / run
        cohort_path = directory / 'cohort.json'
        seal = read(directory / freeze)
        assert sha(cohort_path) == seal['cohort']
        known = read(cohort_path)['mfsa']
        assert not (set(known) & set(results))
        for mid, row in known.items():
            filename = f'mfsa_{mid}.json'
            path = directory / subfolder / filename
            assert sha(path) == seal['files'][filename]
            results[mid] = (row, read(path))
    return results


@lru_cache(maxsize=4)
def profiles(stem):
    for folder in ('cache', 'extension', 'confirmation'):
        local = ROOT / f'exp61/atlas/{folder}'
        path = local / f'{stem}.receipt.json'
        if path.exists():
            receipt = read(path)
            if receipt['state'] == 'complete':
                filename = local / receipt['rows']
                assert sha(filename) == receipt['files'][receipt['rows']]
                return atlas.profiles(dict(receipt, rows=str(filename.resolve())))
    raise FileNotFoundError(stem)


def decisions(data, logits):
    cases = atlas_cases()
    initialize()
    output = {}
    for mid in sorted(logits):
        rank = read(OUT / f'full1_{mid}.json')
        output[mid] = {}
        original, frozen = cases[mid] if mid in cases else (None, None)
        spec = {}
        if original is not None and frozen['state'] == 'complete':
            bank = profiles(f"{original['formula']}_{original['sign']}")
            cutoff = original['neutral_mass'] + (PROTON if original['sign'] == 'pos' else -PROTON) - 1.5
            for channel, selected in (('real', mid), ('donor', original['donor'])):
                views = data[data.molecule_id.eq(selected) & data.adduct.eq(ADDUCT[original['sign']])]
                score_table = atlas.scores(bank, views, cutoff)
                embedding = logits.get(selected)
                spec[channel] = score_table, embedding
                if channel in frozen:
                    replayed = atlas.decide(score_table, fp, embedding, original)
                    expected = frozen[channel]
                    assert replayed['consensus'] == expected['consensus'], (mid, channel)
                    assert replayed['ranks'] == expected['ranks'], (mid, channel)
        for config in names:
            part = rank[config]
            chosen = part['ordered'][:part['cutoff_count']]
            keys = [r[0] for r in chosen]
            smiles = [r[1][3] for r in chosen]
            agreed = bool(original and sum(formula(s)[0] == original['formula'] for s in smiles[:3]) >= 2)
            output[mid][config] = {'base': keys, 'smiles': smiles, 'supports_frozen_formula': agreed,
                                   'atlas_available': bool(spec), 'insertion': {}}
            for channel, (scores, embedding) in spec.items():
                result = atlas.decide(scores, fp, embedding, {'base': keys, 'smiles': smiles})
                output[mid][config]['insertion'][channel] = {
                    'consensus': result['consensus'], 'atlas_alone': result['atlas'],
                    'consensus_formula_guard': result['consensus'] if agreed else None,
                }
    return output


def run():
    panel = ROOT / 'exp29/blind/casmi_blind_panel.parquet'
    assert sha(panel) == read(panel.with_name('blind_manifest.json'))['sha256']
    data = pd.read_parquet(panel)
    logits, logit_receipt = atlas.fingerprints.load_logits('mfsa', panel, data)
    assert len(logits) == 40
    catalogue_rank(logits)
    output = decisions(data, logits)
    dst = OUT / 'blind_decisions.json'
    save(dst, output)
    freeze = {'code_sha256': sha(Path(__file__)), 'protocol_sha256': sha(PROTOCOL),
              'catalogue_freeze_sha256': sha(OUT / 'catalogue_freeze.json'), 'query_sha256': sha(panel),
              'logits': logit_receipt, 'decisions_sha256': sha(dst),
              'ranking_sha256': {mid: sha(OUT / f'full1_{mid}.json') for mid in output}}
    save(OUT / 'predictions_freeze.json', freeze)
    print('Sealed', len(output), 'queries', freeze['decisions_sha256'], flush=True)


if __name__ == '__main__':
    run()
