"""E6: do the in-campaign gains hold for natural-product chemistry?  (protocol addendum E6)
Bench: enveda-180 evaluation molecules, half B, lists of 25 from the public-recipe scorer; HR = validation model.
Strata on the TRUE molecule: COCONUT membership (metric key), RDKit NP-likeness bands, and both.

    .cache/casmi-gpu/Scripts/python.exe -I -B experiments/eprior_20261122/e6_np_strata.py HR_BENCH_NAME
Output: results/e6_np_strata.json, results/e6_query_table.parquet
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDConfig, RDLogger

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
ROOT = HERE.parents[1]
PM = HERE.parent / 'exactmass_prod_20261121'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
sys.path.insert(0, str(HERE.parent / 'col_signals_20261120'))
sys.path.insert(0, os.path.join(RDConfig.RDContribDir, 'NP_Score'))
from s3_fuse import hsplit  # noqa: E402
import npscorer  # noqa: E402

RDLogger.DisableLog('rdApp.*')
LAM = dict(ENERGY=0.35, SHAPE=0.25, ABS=0.45, RATIO=0.17)
GAMMA = 1.5
COCONUT_BIT = 2          # r35 catalogue: source is a bit mask, train = 1, coconut = 2 (checked at run time)


def ci(d, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main():
    name = sys.argv[1]
    df = pd.read_parquet(SRC / 's3_pairs_s9b.parquet', columns=['q', 'is_true', 'SPEC_KIT'] + list(LAM))
    df['HR'] = np.load(PM / 'results' / f'{name}_pairs.npy')
    qi = pd.read_parquet(SRC / 's3_queries_s7.parquet').set_index('q')
    half = pd.Series(np.where(qi.is_np, 'NP', [('A' if hsplit('ab' + s) < 0.5 else 'B') for s in qi.scaffold]), index=qi.index)
    df = df[half.reindex(df.q.values).values == 'B'].reset_index(drop=True)
    # model quality over ALL candidates of each query (pessimistic rank on ties)
    full = {}
    tr = df.is_true.values
    for col in ('SPEC_KIT', 'HR'):
        r = df.groupby('q')[col].rank(ascending=False, method='max').values[tr]
        full[col] = pd.Series(np.where(r <= 25, 1.0 / r, 0.0), index=df.q.values[tr])
    ncand = df.groupby('q').size()
    d = df.sort_values(['q', 'SPEC_KIT'], ascending=[True, False], kind='stable')
    d['pos'] = d.groupby('q').cumcount()
    d = d[d.pos < 25]
    rules = {
        'EPRIOR free': lambda p, e, z: int(np.argmax(p + e)),
        'EPRIOR free and HR agrees': lambda p, e, z: (lambda c: c if z[c] > z[0] else 0)(int(np.argmax(p + e))),
        'HR top-1 takes the lead': lambda p, e, z: int(np.argmax(z)),
        'HR top-1 by 1 sd over the leader': lambda p, e, z: (lambda c: c if z[c] > z[0] + 1.0 else 0)(int(np.argmax(z))),
        'HR top-1 by 1 sd and EPRIOR prefers it': lambda p, e, z: (lambda c: c if (z[c] > z[0] + 1.0 and e[c] > e[0]) else 0)(int(np.argmax(z))),
    }
    rec = []
    for q, g in d.groupby('q', sort=False):
        n = len(g)
        t = np.flatnonzero(g.is_true.values)
        ti = int(t[0]) if len(t) else -1
        ep = sum(LAM[k] * g[k].values for k in LAM)
        zhr = (g.HR.values - g.HR.values.mean()) / max(g.HR.values.std(), 1e-6)
        prior = -GAMMA * np.log(np.arange(1, n + 1))
        base_rr = 1.0 / (ti + 1) if ti >= 0 else 0.0
        row = dict(q=q, ti=ti, base_rr=base_rr)

        def after(lead):
            s = (prior + ep).copy()
            s[lead] = np.inf
            order = np.argsort(-s, kind='stable')
            return 1.0 / (int(np.flatnonzero(order == ti)[0]) + 1) if ti >= 0 else 0.0
        row['keep1'] = after(0) - base_rr
        for label, rule in rules.items():
            c = rule(prior, ep, zhr)
            row[label + '|d'] = after(c) - base_rr
            row[label + '|moved'] = bool(c != 0)
            row[label + '|right'] = bool(c != 0 and ti == c)
            row[label + '|wrong'] = bool(c != 0 and ti == 0)
        rec.append(row)
    T = pd.DataFrame(rec).set_index('q')
    T['kit_full'] = full['SPEC_KIT'].reindex(T.index).fillna(0.0)
    T['hr_full'] = full['HR'].reindex(T.index).fillna(0.0)
    T['n_cand'] = ncand.reindex(T.index)
    T['key'] = qi.key.reindex(T.index)
    # strata on the true molecule
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'normalized_smiles']).drop_duplicates('inchikey14').set_index('inchikey14')
    cat = pd.read_parquet(ROOT / 'experiments/r35_open_retrieval/catalogue/representations.parquet', columns=['key', 'source'])
    bits = sorted(int(v) for v in cat.source.unique())
    n_by_code = {int(k): int(v) for k, v in cat.source.value_counts().items()}
    coco = set(cat.key[(cat.source.values & COCONUT_BIT) > 0])
    T['coconut'] = T.key.isin(coco).values
    fs = npscorer.readNPModel()
    smi = sm.normalized_smiles.reindex(T.key.values).values
    npl = []
    for s in smi:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        npl.append(npscorer.scoreMol(m, fs) if m is not None else np.nan)
    T['npl'] = npl
    T.to_parquet(OUT / 'e6_query_table.parquet')
    strata = {
        'all': np.ones(len(T), bool),
        'COCONUT': T.coconut.values,
        'not COCONUT': ~T.coconut.values,
        'NPL < 0': (T.npl < 0).values,
        'NPL [0,1)': ((T.npl >= 0) & (T.npl < 1)).values,
        'NPL >= 1': (T.npl >= 1).values,
        'NP core (COCONUT and NPL >= 1)': (T.coconut & (T.npl >= 1)).values,
    }
    res = {'catalogue_rows_by_source_code': n_by_code, 'coconut_keys': len(coco), 'npl_missing': int(T.npl.isna().sum())}
    print(f'half B n={len(T)} | catalogue rows by source code {n_by_code} | COCONUT keys {len(coco)} | NPL missing {int(T.npl.isna().sum())}')
    for sname, m in strata.items():
        S = T[m]
        if len(S) < 30:
            print(f'{sname}: n={len(S)} (too few)')
            res[sname] = dict(n=int(len(S)))
            continue
        r = dict(n=int(len(S)), median_candidates=float(S.n_cand.median()), in_list=float((S.ti >= 0).mean()),
                 leader_right=float((S.ti == 0).mean()),
                 kit_full=float(S.kit_full.mean()), hr_full=float(S.hr_full.mean()),
                 hr_minus_kit=dict(delta=float((S.hr_full - S.kit_full).mean()), ci95=ci(S.hr_full - S.kit_full)),
                 list_base=float(S.base_rr.mean()),
                 keep1=dict(delta=float(S.keep1.mean()), ci95=ci(S.keep1)))
        print(f"{sname:32s} n={len(S):5d} cand {r['median_candidates']:.0f} | kit {r['kit_full']:.3f} HR {r['hr_full']:.3f} "
              f"(HR-kit {r['hr_minus_kit']['delta']:+.3f}) | list: in {r['in_list']:.3f} leader ok {r['leader_right']:.3f} | "
              f"EPRIOR keep1 {r['keep1']['delta']:+.4f} [{r['keep1']['ci95'][0]:+.4f},{r['keep1']['ci95'][1]:+.4f}]")
        for label in rules:
            dd = S[label + '|d']
            mv, rt, wr = int(S[label + '|moved'].sum()), int(S[label + '|right'].sum()), int(S[label + '|wrong'].sum())
            r[label] = dict(moved=mv, right=rt, wrong=wr, delta=float(dd.mean()), ci95=ci(dd))
            print(f"      {label:40s} moved {mv:5d} right {rt:5d} wrong {wr:4d} (ratio {rt / max(wr, 1):5.1f}) | "
                  f"MRR {dd.mean():+.4f} [{r[label]['ci95'][0]:+.4f},{r[label]['ci95'][1]:+.4f}]")
        res[sname] = r
    (OUT / 'e6_np_strata.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
