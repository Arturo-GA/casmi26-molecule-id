"""ICE-FT: clean list bench on timsTOF. Held-out enveda-180 molecules (half B of my benches) with the 25 best
candidates of my replica of the public scorer (SPEC_KIT, trained without half B): lists that no model under test has
seen. Used to read the tail fusion (leader kept) and the leader changes with a forward model that is clean too.

    .venv\\Scripts\\python.exe -X utf8 experiments\\ice_ft_own_20261123\\lists_bench.py
Output: payload/E_test.parquet + payload/E_sub.csv (no labels) and private/E_lists.parquet.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAY = HERE / 'payload'
PRIV = HERE / 'private'
SRC = ROOT / 'experiments' / 'col_signals_20261120' / 'results'
N = 2000
COLS = ['molecule_id', 'spectrum_id', 'adduct', 'instrument_type', 'precursor_mz', 'collision_energy_orig', 'ms2_mzs', 'ms2_normalized_intensities']


def h(s):
    return int(hashlib.blake2b(s.encode(), digest_size=8).hexdigest(), 16)


def main():
    PRIV.mkdir(exist_ok=True)
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'normalized_smiles', 'in_enveda180', 'in_np_examples'])
    pm = pd.read_parquet(SRC / 'pool_meta.parquet', columns=['key', 'smiles'])
    ukey = np.concatenate([sm.inchikey14.values, pm.key.values])
    usmi = np.concatenate([sm.normalized_smiles.values, pm.smiles.values])
    pairs = pd.read_parquet(SRC / 's3_pairs_s7.parquet', columns=['q', 'c', 'is_true', 'SPEC_KIT'])
    pairs = pairs[sm.in_enveda180.values[pairs.q.values] & ~sm.in_np_examples.values[pairs.q.values]]
    qs = np.array(sorted(pairs.q.unique(), key=lambda q: h(sm.inchikey14.values[q])))[:N]
    pairs = pairs[pairs.q.isin(set(qs))].copy()
    pairs['mol'] = sm.inchikey14.values[pairs.q.values]
    pairs['key'] = ukey[pairs.c.values]
    pairs['smiles'] = usmi[pairs.c.values]
    pairs = pairs.dropna(subset=['SPEC_KIT', 'smiles']).sort_values(['mol', 'SPEC_KIT'], ascending=[True, False], kind='stable')
    pairs = pairs.drop_duplicates(['mol', 'key'])
    pairs['pos'] = pairs.groupby('mol').cumcount()
    full = pairs[pairs.is_true].set_index('mol').pos
    top = pairs[pairs.pos < 25].copy()
    mols = sorted(top.mol.unique())
    mid = {m: f'E{i:05d}' for i, m in enumerate(mols)}
    top['molecule_id'] = top.mol.map(mid)
    pf = pq.ParquetFile(ROOT / 'data' / 'train.parquet')
    need = ['ingest_lib', 'inchikey14', 'adduct', 'instrument_type', 'precursor_mz', 'collision_energy_orig', 'ms2_mzs', 'ms2_normalized_intensities']
    parts = []
    for g in range(pf.metadata.num_row_groups):
        head = pf.read_row_group(g, columns=['ingest_lib', 'inchikey14']).to_pandas()
        m = head.inchikey14.isin(mid).values & (head.ingest_lib == 'enveda-180').values
        if m.any():
            parts.append(pf.read_row_group(g, columns=need).to_pandas()[m])
    sp = pd.concat(parts, ignore_index=True)
    sp['molecule_id'] = sp.inchikey14.map(mid)
    sp = sp.sort_values('molecule_id').reset_index(drop=True)
    sp['spectrum_id'] = [f'{m}_s{i:03d}' for m, i in zip(sp.molecule_id, sp.groupby('molecule_id').cumcount())]
    top = top[top.molecule_id.isin(set(sp.molecule_id))]
    pq.write_table(pa.Table.from_pandas(sp[COLS], preserve_index=False), PAY / 'E_test.parquet', compression='zstd')
    top.sort_values(['molecule_id', 'pos']).groupby('molecule_id').smiles.agg(';'.join).reset_index().to_csv(PAY / 'E_sub.csv', index=False)
    top[['molecule_id', 'mol', 'pos', 'smiles', 'key', 'is_true', 'SPEC_KIT']].to_parquet(PRIV / 'E_lists.parquet', index=False)
    tin = top.groupby('molecule_id').is_true.any()
    rr = top[top.is_true].set_index('molecule_id').pos.map(lambda p: 1 / (p + 1)).reindex(tin.index).fillna(0)
    st = dict(molecules=int(len(tin)), spectra=int(len(sp)), truth_in_top25=int(tin.sum()), base_mrr=float(rr.mean()), base_top1=int((rr == 1).sum()),
              candidates_median=float(top.groupby('molecule_id').size().median()), spectra_per_molecule_median=float(sp.groupby('molecule_id').size().median()),
              full_rank_median=float(full.median()), bytes_test=(PAY / 'E_test.parquet').stat().st_size)
    (PAY / 'E_bench.json').write_text(json.dumps(st, indent=1), encoding='utf-8')
    print(json.dumps(st, indent=1))


if __name__ == '__main__':
    main()
