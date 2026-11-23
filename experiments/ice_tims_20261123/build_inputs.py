"""ICE-TIMS: build the three input sets for the pod. Labels and identity maps stay in private/ on this PC.

    .venv\\Scripts\\python.exe -I -X utf8 experiments\\ice_tims_20261123\\build_inputs.py
Output: payload/{A,B,C,C24}_test.parquet, payload/{A,B,C,C24}_sub.csv, payload/MANIFEST.json, private/B_lists.parquet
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
R10 = ROOT / 'experiments' / 'r10_r8_confirmation_0479_gpu'
SRC = ROOT / 'experiments' / 'col_signals_20261120' / 'results'
EXT = ROOT / 'research' / 'external' / 'fold_safe_fpnet_meta'
COLS = ['molecule_id', 'spectrum_id', 'adduct', 'instrument_type', 'precursor_mz', 'collision_energy_orig',
        'ms2_mzs', 'ms2_normalized_intensities']


def write_test(df, name):
    t = pa.Table.from_pandas(df[COLS].reset_index(drop=True), preserve_index=False)
    pq.write_table(t, PAY / f'{name}_test.parquet', compression='zstd')


def set_a():
    q = pd.read_parquet(R10 / 'upload' / 'queries.parquet', columns=COLS)
    sub = pd.read_csv(R10 / 'output' / 'r10_baseline_0479.csv', dtype=str, keep_default_na=False)
    ev = pd.read_parquet(R10 / 'output' / 'neural_candidate_features.parquet', columns=['molecule_id', 'smiles', 'baseline_rank'])
    ref = ev.sort_values(['molecule_id', 'baseline_rank']).groupby('molecule_id').smiles.agg(';'.join)
    assert set(sub.molecule_id) == set(q.molecule_id) == set(ref.index) and len(sub) == 512
    same = int((sub.set_index('molecule_id').smiles == ref.reindex(sub.molecule_id).values).sum())
    # the csv keeps the pipeline's own SMILES strings; the feature table stores another spelling: keys are computed when scoring
    write_test(q, 'A')
    sub.to_csv(PAY / 'A_sub.csv', index=False)
    return dict(molecules=512, spectra=int(len(q)), lists_equal_feature_table=same)


def set_b():
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'normalized_smiles', 'in_np_examples'])
    pm = pd.read_parquet(SRC / 'pool_meta.parquet', columns=['key', 'smiles'])
    smi = dict(zip(pm.key, pm.smiles))
    smi.update(dict(zip(sm.inchikey14, sm.normalized_smiles)))     # train structures win
    ids = pd.read_parquet(EXT / 'panel_metric_identities.parquet')
    sc = pd.read_parquet(EXT / 'panel_fpnet_scores.parquet')
    d = ids.merge(sc, on=['molecule', 'candidate_row', 'tier_row'], how='left').dropna(subset=['ab_full'])
    e = d.groupby(['molecule', 'scorer_key'], as_index=False)['ab_full'].max()
    e['smiles'] = e.scorer_key.map(smi)
    no_smiles = int(e.smiles.isna().sum())
    e = e.dropna(subset=['smiles'])
    e['is_true'] = e.scorer_key == e.molecule
    ok = e.groupby('molecule').agg(t=('is_true', 'sum'), n=('is_true', 'size'))
    e = e[e.molecule.isin(ok.index[(ok.t == 1) & (ok.n >= 2)])]
    e = e.sort_values(['molecule', 'ab_full'], ascending=[True, False], kind='stable')
    e['pos'] = e.groupby('molecule').cumcount()
    full_rank = e[e.is_true].set_index('molecule').pos + 1
    top = e[e.pos < 25].copy()
    mols = sorted(top.molecule.unique())
    mid = {m: f'B{i:04d}' for i, m in enumerate(mols)}
    top['molecule_id'] = top.molecule.map(mid)
    # spectra of those molecules from the competition training file (natural-product examples only)
    pf = pq.ParquetFile(ROOT / 'data' / 'train.parquet')
    want = set(mols)
    need = ['ingest_lib', 'inchikey14', 'adduct', 'instrument_type', 'precursor_mz', 'collision_energy_orig', 'ms2_mzs', 'ms2_normalized_intensities']
    parts, libs = [], {}
    for g in range(pf.metadata.num_row_groups):
        head = pf.read_row_group(g, columns=['ingest_lib', 'inchikey14']).to_pandas()
        m = head.inchikey14.isin(want).values & (head.ingest_lib == 'enveda-np-examples').values
        if m.any():
            t = pf.read_row_group(g, columns=need).to_pandas()[m]
            parts.append(t)
            for k, v in t.ingest_lib.value_counts().items():
                libs[k] = libs.get(k, 0) + int(v)
    sp = pd.concat(parts, ignore_index=True)
    sp['molecule_id'] = sp.inchikey14.map(mid)
    sp = sp.sort_values(['molecule_id']).reset_index(drop=True)
    sp['spectrum_id'] = [f'{m}_s{i:03d}' for m, i in zip(sp.molecule_id, sp.groupby('molecule_id').cumcount())]
    have = set(sp.molecule_id)
    top = top[top.molecule_id.isin(have)]
    write_test(sp, 'B')
    sub = top.sort_values(['molecule_id', 'pos']).groupby('molecule_id').smiles.agg(';'.join).reset_index()
    sub.to_csv(PAY / 'B_sub.csv', index=False)
    PRIV.mkdir(exist_ok=True)
    top[['molecule_id', 'molecule', 'pos', 'smiles', 'scorer_key', 'is_true', 'ab_full']].to_parquet(PRIV / 'B_lists.parquet', index=False)
    truth_in = top.groupby('molecule_id').is_true.any()
    return dict(molecules=int(len(sub)), spectra=int(len(sp)), libs=libs, candidates_without_smiles=no_smiles,
                truth_in_top25=int(truth_in.sum()), base_mrr=float(np.mean([1 / (p + 1) for p in top[top.is_true].pos]) * truth_in.mean()),
                instruments=sp.instrument_type.value_counts().to_dict(), spectra_per_molecule_median=float(sp.groupby('molecule_id').size().median()),
                full_rank_median=float(full_rank.median()))


def set_c():
    t = pd.read_parquet(ROOT / 'data' / 'test.parquet', columns=COLS)
    sub = pd.read_csv(ROOT / 'submissions' / 'public_best_20261116' / 'run_v1' / 'final_audits' / 'submission.csv', dtype=str, keep_default_na=False)
    assert set(sub.molecule_id) == set(t.molecule_id) and len(sub) == 400
    write_test(t, 'C')
    sub.to_csv(PAY / 'C_sub.csv', index=False)
    first = sorted(sub.molecule_id)[:24]
    write_test(t[t.molecule_id.isin(first)], 'C24')
    sub[sub.molecule_id.isin(first)].to_csv(PAY / 'C24_sub.csv', index=False)
    return dict(molecules=400, spectra=int(len(t)), candidates_median=float(sub.smiles.str.split(';').str.len().median()),
                subset=24, subset_spectra=int(t.molecule_id.isin(first).sum()))


def main():
    PAY.mkdir(exist_ok=True)
    rep = dict(A=set_a(), B=set_b(), C=set_c())
    files = {}
    for p in sorted(PAY.glob('*')):
        if p.name == 'MANIFEST.json':
            continue
        files[p.name] = dict(bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    rep['files'] = files
    rep['total_bytes'] = sum(f['bytes'] for f in files.values())
    (PAY / 'MANIFEST.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in rep.items() if k != 'files'}, indent=1))
    print({k: v['bytes'] for k, v in files.items()})


if __name__ == '__main__':
    main()
