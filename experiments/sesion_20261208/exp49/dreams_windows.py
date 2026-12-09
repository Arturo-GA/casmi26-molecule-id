"""Export standalone DreaMS cos+mass top ten, without reading any labels or baseline lists."""

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import RDLogger


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp43'))
from run import HERE as EXP43, PANELS, MASSES, POOL, VECTORS, cell44, digest, pool_setup, read, save


def complete_top10(smiles, scores, key):
    """Score ties by their worst position among distinct metric identities."""
    order = np.argsort(-scores, kind='stable')
    ranked, pos = {}, 0
    while pos < len(order) and len(ranked) < 10:
        group = set()
        end = pos
        while end < len(order) and float(scores[order[pos]]) - float(scores[order[end]]) <= 1e-12:
            identity = key(str(smiles[order[end]]))
            if identity is not None and identity not in ranked:
                group.add(identity)
            if len(ranked) + len(group) > 10:
                return ranked
            end += 1
        high = len(ranked) + len(group)
        for identity in sorted(group):
            ranked[identity] = high
        pos = end
    return ranked


def export(key):
    frozen = read(EXP43 / 'predictions.json')
    manifest = EXP43 / 'sources.json'
    assert digest(manifest) == frozen['sources']
    scope, _ = cell44()
    pool_setup(scope)
    record = {'script_sha256': digest(Path(__file__)), 'published_source_receipt': digest(manifest),
              'prescore': 'DreaMS six-block cosine plus the published 0.1 bonus within 10 ppm of the first finite view mass',
              'scope': 'union of mass windows for all encodable views; cap 4000 candidates per view',
              'ties': 'max/worst rank by official key; exclude groups crossing position 10',
              'pool': digest(POOL), 'mass': digest(MASSES), 'vectors': read(manifest)['hashes']['vectors\\mol_vectors.npy'],
              'panels': {}}
    for panel, (replay, source) in PANELS.items():
        query_file = source / 'blind/casmi_blind_panel.parquet'
        embedding_file = EXP43 / f'{panel}_embeddings.npz'
        assert digest(query_file) == read(replay / 'replay_audit.json')['query_sha']
        assert digest(embedding_file) == frozen['panels'][panel]['embed']
        data = pd.read_parquet(query_file, columns=['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz'])
        with np.load(embedding_file, allow_pickle=False) as emb:
            assert emb['source_sha256'].item() == digest(query_file)
            scans = data.iloc[emb['input_rows']]
            assert scans.spectrum_id.tolist() == emb['spectrum_ids'].tolist()
            z = scope['_bnorm'](emb['z'])
        first = {}
        neutral_by_mol, indexes = defaultdict(list), defaultdict(list)
        for index, row in enumerate(scans.itertuples(index=False)):
            indexes[row.molecule_id].append(index)
            neutral = scope['_neutral'](float(row.precursor_mz), row.adduct)
            neutral_by_mol[row.molecule_id].append(float(neutral) if neutral is not None else np.nan)
            if neutral is not None and np.isfinite(neutral):
                first.setdefault(row.molecule_id, float(neutral))
        scope['_neutm'] = neutral_by_mol
        output = []
        for mid in sorted(indexes):
            candidates = scope['_window'](mid)
            if not candidates:
                continue
            query = scope['_bnorm'](z[indexes[mid]].mean(0, keepdims=True))[0]
            vectors = scope['_bnorm'](np.asarray(scope['_mv'][candidates], dtype=np.float32))
            score = (vectors @ query / 6).astype(np.float64)
            target = first.get(mid)
            if target is not None and target > 0:
                ppm = abs(scope['_pmass'][candidates]-target)/target*1e6
                score += 0.1 * np.maximum(0, 1-ppm/10)
            ranked = complete_top10(scope['_smis'][candidates], score, key)
            output.extend((mid, identity, rank) for identity, rank in ranked.items())
        frame = pd.DataFrame(output, columns=['molecule_id', 'metric_key', 'rank_high'])
        frame['rank_high'] = frame.rank_high.astype('int32')
        file = HERE / f'dreams_{panel}.parquet'
        frame.to_parquet(file, index=False)
        record['panels'][panel] = {'query': digest(query_file), 'embeddings': digest(embedding_file),
                                   'output': digest(file), 'queries': len(indexes), 'queries_ranked': frame.molecule_id.nunique(),
                                   'rows': len(frame)}
        print(panel, record['panels'][panel], flush=True)
    save(HERE / 'dreams_manifest.json', record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / 'tools'))
    from metric_key import metric_key

    RDLogger.DisableLog('rdApp.*')
    export(lru_cache(None)(metric_key))
