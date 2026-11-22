"""P9: what kind of mistakes remain on the natural-product panel after fusing the public FPNet with the HR model?
For each molecule: candidates with a published identity (the gate set), formula of each candidate, and whether the
wrong leader has the answer's formula.  Also the "formula oracle": ranking restricted to candidates of the true
formula, which bounds what a perfect formula signal would add.
    .venv/Scripts/python.exe -I -B experiments/exactmass_prod_20261121/p9_failures.py NAME
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
EXT = HERE.parents[1] / 'research' / 'external' / 'fold_safe_fpnet_meta'
sys.path.insert(0, str(HERE))
import rankfuse as RF  # noqa: E402


def main():
    name = sys.argv[1]
    lam = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'in_np_examples', 'molecular_formula'])
    pm = pd.read_parquet(SRC / 'pool_meta.parquet', columns=['key', 'formula'])
    ukey = np.concatenate([sm.inchikey14.values, pm.key.values])
    uform = np.concatenate([sm.molecular_formula.values, pm.formula.values])
    pairs = pd.read_parquet(SRC / 's3_pairs_s7.parquet', columns=['q', 'c', 'is_true', 'same_formula'])
    pairs['hr'] = np.load(OUT / f'{name}_pairs.npy')
    pairs = pairs[sm.in_np_examples.values[pairs.q.values]].copy()
    pairs['molecule'] = sm.inchikey14.values[pairs.q.values]
    pairs['scorer_key'] = ukey[pairs.c.values]
    pairs['formula'] = uform[pairs.c.values]
    ids = pd.read_parquet(EXT / 'panel_metric_identities.parquet')
    sc = pd.read_parquet(EXT / 'panel_fpnet_scores.parquet')
    d = ids.merge(sc, on=['molecule', 'candidate_row', 'tier_row'], how='left').dropna(subset=['fold0_full'])
    e = d.groupby(['molecule', 'scorer_key'], as_index=False)['fold0_full'].max()
    e = e.merge(pairs.drop_duplicates(['molecule', 'scorer_key'])[['molecule', 'scorer_key', 'hr', 'same_formula', 'formula']],
                on=['molecule', 'scorer_key'], how='inner')
    e['is_true'] = e.scorer_key == e.molecule
    ok = e.groupby('molecule').agg(t=('is_true', 'sum'), n=('is_true', 'size'))
    e = e[e.molecule.isin(ok.index[(ok.t == 1) & (ok.n >= 2)])]
    rows = []
    for mol, g in e.groupby('molecule', sort=True):
        zf, zh = RF.zscore(g.fold0_full.values), RF.zscore(g.hr.values)
        ti = int(np.flatnonzero(g.is_true.values)[0])
        sf = g.same_formula.values
        rec = dict(molecule=mol, n=len(g), n_same_formula=int(sf.sum()), n_formulas=int(g.formula.nunique()))
        for label, s in (('fpnet', zf), ('hr', zh), ('fused', zf + lam * zh)):
            rank = 1 + int((s > s[ti]).sum())
            rank_f = 1 + int((s[sf] > s[ti]).sum())
            top = int(np.argmax(s))
            rec.update({f'{label}_rank': rank, f'{label}_rank_formula_oracle': rank_f,
                        f'{label}_leader_same_formula': bool(sf[top])})
        rows.append(rec)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f'p9_failures_{name}.csv', index=False)
    rr = lambda r: np.where(r <= 25, 1 / r, 0.0)  # noqa: E731
    res = {'n': len(t), 'mean_candidates': float(t.n.mean()), 'mean_same_formula': float(t.n_same_formula.mean()),
           'mean_distinct_formulas': float(t.n_formulas.mean())}
    print(f"panel n={len(t)} candidates {t.n.mean():.1f} | same formula as the answer {t.n_same_formula.mean():.1f} | distinct formulas {t.n_formulas.mean():.1f}")
    for label in ('fpnet', 'hr', 'fused'):
        r, rf = t[f'{label}_rank'].values, t[f'{label}_rank_formula_oracle'].values
        wrong = r > 1
        res[label] = dict(mrr=float(rr(r).mean()), top1=float((r == 1).mean()), mrr_formula_oracle=float(rr(rf).mean()),
                          top1_formula_oracle=float((rf == 1).mean()), wrong=int(wrong.sum()),
                          wrong_leader_other_formula=int((wrong & ~t[f'{label}_leader_same_formula'].values).sum()),
                          wrong_leader_same_formula=int((wrong & t[f'{label}_leader_same_formula'].values).sum()))
        v = res[label]
        print(f"{label:6s} MRR {v['mrr']:.4f} top1 {v['top1']:.3f} | formula oracle MRR {v['mrr_formula_oracle']:.4f} top1 {v['top1_formula_oracle']:.3f} | "
              f"wrong leaders {v['wrong']}: other formula {v['wrong_leader_other_formula']}, same formula (isomer) {v['wrong_leader_same_formula']}")
    (OUT / f'p9_failures_{name}.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
