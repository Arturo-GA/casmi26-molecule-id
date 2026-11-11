"""Expected catalogue coverage of the OBSERVED R34 panels (development, internal) without R35 outputs.

Reads: R34 inputs/{development,internal}_ids.npy (row indices), R32 data/training_identities.parquet
(key, formula, n_heavy, mass, elements, rare, libs, role) at those rows only, E00 metric_keys.parquet,
COCONUT inchikey column, and the rejected-row tables written by audit_coconut_structures.py.
Prints and saves aggregate counts only: no key, SMILES or identity is written. No sealed data.
Requires coconut_rejected.parquet and train_rejected.parquet (run audit_coconut_structures.py first).

usage: python -I audit_development_coverage.py [project_root]
writes: counts_development_coverage.json
"""
import os
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_n] = '1'
import sys, json, time, collections
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.parquet as pq

pa.set_cpu_count(1); pa.set_io_thread_count(1)
HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1]
R32 = ROOT / 'experiments/r32_representation_foundation'
R34 = ROOT / 'experiments/r34_structural_finetuning'
R35 = ROOT / 'experiments/r35_open_retrieval'
E00 = ROOT / 'experiments/b0_e00_metric_key/results/metric_keys.parquet'
COCO = ROOT / 'data/external/coconut/coconut_structures.parquet'


def main():
    t0 = time.time()
    out = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), identities_printed=False)
    e = pq.read_table(E00, use_threads=False).to_pandas()
    train_rej = pd.read_parquet(HERE / 'train_rejected.parquet')
    coco_rej = pd.read_parquet(HERE / 'coconut_rejected.parquet')
    e['accepted'] = ~e.normalized_smiles.isin(set(train_rej.normalized_smiles))
    key_reps = e[e.accepted].groupby('metric_key').normalized_smiles.nunique()
    key_ik = e.groupby('metric_key').inchikey14.agg(lambda s: set(s))
    coco = pq.read_table(COCO, columns=['inchikey'], use_threads=False).to_pandas()
    ik14 = coco.inchikey.fillna('').astype(str).str[:14]
    acc = np.ones(len(coco), bool); acc[coco_rej.row.to_numpy()] = False
    coco_ik_acc = set(ik14[acc & (ik14.str.len() == 14)]); coco_ik_all = set(ik14[ik14.str.len() == 14])
    meta = pq.read_table(R32 / 'data/training_identities.parquet',
                         columns=['molecule_index', 'key', 'formula', 'n_heavy', 'mass', 'elements', 'rare', 'libs', 'role'],
                         use_threads=False).to_pandas()
    out['r32_training_identities_rows'] = len(meta)
    out['r32_role_counts'] = {str(k): int(v) for k, v in meta.role.value_counts().items()}
    formula_counts_train = e.assign(formula=np.nan)  # placeholder, formulas come from R32 meta below
    all_formula_counts = meta.formula.value_counts()
    e00_keys = set(e.metric_key.dropna())
    for panel in ('development', 'internal'):
        ids = np.load(R34 / f'inputs/{panel}_ids.npy', allow_pickle=False)
        roster = meta.iloc[ids]
        keys = roster.key.to_numpy()
        in_e00 = np.array([k in e00_keys for k in keys])
        reps = np.array([int(key_reps.get(k, 0)) for k in keys])
        iks = [key_ik.get(k, set()) for k in keys]
        in_coco_acc = np.array([bool(s & coco_ik_acc) for s in iks])
        in_coco_all = np.array([bool(s & coco_ik_all) for s in iks])
        same_formula_in_r32 = np.array([int(all_formula_counts.get(f, 0)) - 1 for f in roster.formula])
        rare = roster.rare.to_numpy(bool)
        res = dict(queries=int(len(ids)), unique_keys=int(len(set(keys))), role_counts={str(k): int(v) for k, v in roster.role.value_counts().items()},
                   key_in_e00_train_cache=int(in_e00.sum()),
                   key_with_zero_accepted_train_representation=int((reps == 0).sum()),
                   accepted_train_reps_hist={str(k): int(v) for k, v in collections.Counter(reps.tolist()).items()},
                   expected_union_coverage_lower_bound=int((reps > 0).sum()),
                   inchikey14_in_coconut_accepted_rows=int(in_coco_acc.sum()),
                   inchikey14_in_coconut_any_row=int(in_coco_all.sum()),
                   coconut_coverage_note='connectivity-level match of the query identity inchikey14 against COCONUT InChIKey blocks that pass the R35 domain filters; lower bound for the R35 coconut catalogue (tautomer-canonical merges can add), upper bound if COCONUT key canonicalisation fails',
                   rare=int(rare.sum()), rare_in_coconut_accepted=int((rare & in_coco_acc).sum()),
                   same_formula_rivals_in_r32_catalogue_hist={'0': int((same_formula_in_r32 == 0).sum()), '1': int((same_formula_in_r32 == 1).sum()),
                                                              '2-9': int(((same_formula_in_r32 >= 2) & (same_formula_in_r32 <= 9)).sum()),
                                                              '10+': int((same_formula_in_r32 >= 10).sum())},
                   n_heavy={f'p{p}': int(np.percentile(roster.n_heavy, p)) for p in (1, 5, 50, 95, 99)},
                   mass={f'p{p}': float(np.percentile(roster.mass, p)) for p in (1, 5, 50, 95, 99)},
                   libs_membership={s: int(roster.libs.astype(str).str.contains(s, regex=False).sum()) for s in ['enveda-180', 'enveda-np', 'gnps', 'riken', 'mona', 'massbank', 'msdial']})
        obs = np.load(R35 / f'inputs/{panel}_observed.npz', allow_pickle=False)
        adduct_names = json.loads((R32 / 'target_contract.json').read_text(encoding='utf-8-sig'))['adducts']
        ad = obs['adduct']
        res['views_adduct_counts'] = {adduct_names[int(k)]: int(v) for k, v in zip(*np.unique(ad, return_counts=True))}
        res['queries_with_two_different_adducts'] = int((ad[:, 0] != ad[:, 1]).sum())
        res['queries_with_mixed_polarity_views'] = int((np.array([a.endswith('+') for a in adduct_names])[ad[:, 0]] != np.array([a.endswith('+') for a in adduct_names])[ad[:, 1]]).sum())
        res['precursor_mz'] = {f'p{p}': float(np.percentile(obs['precursor'], p)) for p in (1, 5, 50, 95, 99)}
        res['views_neutral_mass_disagreement_ppm'] = {f'p{p}': float(np.percentile(np.abs(obs['neutral'][:, 0] - obs['neutral'][:, 1]) / obs['precursor'].mean(1) * 1e6, p)) for p in (50, 90, 99, 100)}
        out[panel] = res
    out['all_keys_accepted_reps_hist'] = {str(k): int(v) for k, v in key_reps.value_counts().sort_index().items()}
    out['seconds'] = round(time.time() - t0, 1)
    (HERE / 'counts_development_coverage.json').write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding='utf8')
    print(json.dumps({p: {k: out[p][k] for k in ('queries', 'key_in_e00_train_cache', 'key_with_zero_accepted_train_representation',
                                                   'inchikey14_in_coconut_accepted_rows', 'inchikey14_in_coconut_any_row', 'rare', 'rare_in_coconut_accepted')}
                      for p in ('development', 'internal')}, indent=1))


if __name__ == '__main__':
    main()
