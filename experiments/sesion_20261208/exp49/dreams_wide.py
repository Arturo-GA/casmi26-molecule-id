"""Export a separate top 25 sensitivity from the frozen DreaMS embeddings."""

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import RDLogger

from dreams_windows import HERE, EXP43, PANELS, cell44, digest, pool_setup, read, save


def rank25(smiles, values, key):
    order = np.argsort(-values, kind='stable')
    durable = {}
    start = 0
    while start < len(order) and len(durable) < 25:
        tied = set()
        end = start
        while end < len(order) and float(values[order[start]]) - float(values[order[end]]) <= 1e-12:
            identity = key(str(smiles[order[end]]))
            if identity is not None and identity not in durable:
                tied.add(identity)
            if len(durable) + len(tied) > 25:
                return durable
            end += 1
        high = len(durable) + len(tied)
        durable.update((identity, high) for identity in sorted(tied))
        start = end
    return durable


def export(key):
    top10_path = HERE / 'dreams_manifest.json'
    top10 = read(top10_path)
    scope, _ = cell44()
    pool_setup(scope)
    result = {'script_sha256': digest(Path(__file__)), 'top10_manifest_sha256': digest(top10_path),
              'basis': 'Full published DreaMS window cosine plus the same mass bonus and complete ties, limit 25',
              'panels': {}}
    for panel, (_, source) in PANELS.items():
        base = top10['panels'][panel]
        assert digest(HERE / f'dreams_{panel}.parquet') == base['output']
        query_file = source / 'blind/casmi_blind_panel.parquet'
        embedding_file = EXP43 / f'{panel}_embeddings.npz'
        assert digest(query_file) == base['query'] and digest(embedding_file) == base['embeddings']
        data = pd.read_parquet(query_file, columns=['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz'])
        with np.load(embedding_file, allow_pickle=False) as embedding:
            assert embedding['source_sha256'].item() == base['query']
            scans = data.iloc[embedding['input_rows']]
            assert scans.spectrum_id.tolist() == embedding['spectrum_ids'].tolist()
            z = scope['_bnorm'](embedding['z'])
        first, addresses, neutrals = {}, defaultdict(list), defaultdict(list)
        for i, r in enumerate(scans.itertuples(index=False)):
            m = scope['_neutral'](float(r.precursor_mz), r.adduct)
            addresses[r.molecule_id].append(i)
            neutrals[r.molecule_id].append(float(m) if m is not None else np.nan)
            if m is not None and np.isfinite(m):
                first.setdefault(r.molecule_id, float(m))
        scope['_neutm'] = neutrals
        rows = []
        for mid, idx in sorted(addresses.items()):
            window = scope['_window'](mid)
            if not window:
                continue
            query = scope['_bnorm'](z[idx].mean(0, keepdims=True))[0]
            score = (scope['_bnorm'](np.asarray(scope['_mv'][window], dtype=np.float32)) @ query / 6).astype(float)
            target = first.get(mid)
            if target is not None and target > 0:
                ppm = abs(scope['_pmass'][window]-target)/target*1e6
                score += 0.1 * np.maximum(0, 1-ppm / 10)
            rows.extend((mid, identity, r) for identity, r in rank25(scope['_smis'][window], score, key).items())
        output = pd.DataFrame(rows, columns=['molecule_id', 'metric_key', 'rank_high'])
        output.rank_high = output.rank_high.astype('int32')
        previous = pd.read_parquet(HERE / f'dreams_{panel}.parquet')
        columns = ['molecule_id', 'rank_high', 'metric_key']
        pd.testing.assert_frame_equal(output[output.rank_high.le(10)].sort_values(columns).reset_index(drop=True),
                                      previous.sort_values(columns).reset_index(drop=True), check_exact=True)
        file = HERE / f'dreams_wide_{panel}.parquet'
        output.to_parquet(file, index=False)
        result['panels'][panel] = {'output_sha256': digest(file), 'query_sha256': base['query'],
                                    'embeddings_sha256': base['embeddings'], 'rows': len(output),
                                    'queries_ranked': output.molecule_id.nunique(), 'exact_top10_subset': True}
        print(panel, result['panels'][panel], flush=True)
    save(HERE / 'dreams_wide_manifest.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / 'tools'))
    from metric_key import metric_key

    RDLogger.DisableLog('rdApp.*')
    export(lru_cache(None)(metric_key))
