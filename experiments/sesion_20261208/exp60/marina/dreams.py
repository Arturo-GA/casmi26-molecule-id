"""Recover representatives for the already frozen DreaMS top-25 keys."""

from collections import defaultdict
from functools import lru_cache
import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import RDLogger

from download import HERE, ROOT
from model import digest, read


PANELS = {'rypar': 'exp03/panel', 'ciead': 'exp03/panel/ciead', 'myco': 'exp07/myco_panel'}
EXP49 = ROOT / 'exp49'
EXP43 = ROOT / 'exp43'
OUT = HERE / 'dreams'


def reference_module():
    spec = importlib.util.spec_from_file_location('exp43_frozen_dreams', EXP43 / 'run.py')
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(EXP43))
    spec.loader.exec_module(module)
    return module


def candidates(key):
    OUT.mkdir(exist_ok=True)
    original = read(EXP49 / 'dreams_wide_manifest.json')
    ref = reference_module()
    scope, _ = ref.cell44()
    ref.pool_setup(scope)
    asset = read(EXP49 / 'dreams_manifest.json')
    assert digest(ref.POOL) == asset['pool'] and digest(ref.MASSES) == asset['mass']
    table = pd.read_parquet(ref.POOL, columns=['smiles', 'key'])
    verified = {'pool_sha256': asset['pool'], 'masses_sha256': asset['mass'], 'report': {}}
    for panel, prefix in PANELS.items():
        stamp = original['panels'][panel]
        source = EXP49 / f'dreams_wide_{panel}.parquet'
        precursors = ROOT / prefix / 'blind/casmi_blind_panel.parquet'
        embedded = EXP43 / f'{panel}_embeddings.npz'
        assert digest(source) == stamp['output_sha256'] and digest(precursors) == stamp['query_sha256']
        assert digest(embedded) == stamp['embeddings_sha256']
        order = pd.read_parquet(source)
        use = table.loc[table.key.isin(set(order.metric_key))]
        straightforward = {k:s for s,k in use.itertuples(index=False, name=None) if key(s) == k}
        raw = pd.read_parquet(precursors, columns=['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz'])
        with np.load(embedded, allow_pickle=False) as emb:
            scans = raw.iloc[emb['input_rows']]
            assert scans.spectrum_id.tolist() == emb['spectrum_ids'].tolist()
            z = scope['_bnorm'](emb['z'])
        addresses, neutrals, first = defaultdict(list), defaultdict(list), {}
        for i, row in enumerate(scans.itertuples(index=False)):
            mass = scope['_neutral'](float(row.precursor_mz), row.adduct)
            addresses[row.molecule_id].append(i)
            neutrals[row.molecule_id].append(float(mass) if mass is not None else np.nan)
            if mass is not None and np.isfinite(mass):
                first.setdefault(row.molecule_id, float(mass))
        scope['_neutm'] = neutrals
        representatives = []
        for mid, rows in order.groupby('molecule_id'):
            resolved = {k: straightforward[k] for k in rows.metric_key if k in straightforward}
            missing = set(rows.metric_key).difference(resolved)
            if missing:
                window = scope['_window'](mid)
                query = scope['_bnorm'](z[addresses[mid]].mean(0, keepdims=True))[0]
                scores = (scope['_bnorm'](np.asarray(scope['_mv'][window], dtype=np.float32)) @ query / 6).astype(float)
                target = first.get(mid)
                if target is not None and target > 0:
                    ppm = abs(scope['_pmass'][window] - target) / target * 1e6
                    scores += .1 * np.maximum(0, 1 - ppm / 10)
                for idx in np.argsort(-scores, kind='stable'):
                    s = str(scope['_smis'][window[idx]])
                    identity = key(s)
                    if identity in missing:
                        resolved[identity] = s
                        missing.remove(identity)
                        if not missing:
                            break
            assert not missing, (panel, mid, missing)
            representatives.extend((mid, row.metric_key, row.rank_high, resolved[row.metric_key]) for row in rows.itertuples())
        frame = pd.DataFrame(representatives, columns=['molecule_id', 'metric_key', 'rank_high', 'smiles'])
        assert len(frame) == len(order)
        destination = OUT / f'{panel}.parquet'
        frame.to_parquet(destination, index=False)
        verified['report'][panel] = {'existing_ranks_sha256': digest(source), 'output_sha256': digest(destination),
                                     'n_rows': len(frame), 'exact_pool_keys': len(straightforward)}
        print(panel, 'frozen DreaMS keys resolved', len(frame), flush=True)
    ref.save(OUT / 'manifest.json', verified)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / 'tools'))
    from metric_key import metric_key

    RDLogger.DisableLog('rdApp.*')
    candidates(lru_cache(None)(metric_key))
