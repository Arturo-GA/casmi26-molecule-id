"""EXP102: how many lists are blind to ICEBERG / GLACIER, why, and what it costs on the 357 clean.

Coverage is not stored per molecule in the panel replay, so it is reconstructed from the documented
eligibility rule of both re-scorers (their READMEs: "over the molecule's covered spectra
([M+H]+ / [M+Na]+, positive mode)") and cross-checked against the replay's own counts
(n_ice_scored 558, n_gl_scored 571 of 607, n_neg_fused 33).

GLACIER additionally runs the H1N1 policy, whose audit gives the causes: h_only, na_dropped, proxy.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402

W = ROOT / 'exp100/out/w_base'
ICE_ADDUCTS = {'[M+H]+', '[M+Na]+'}


def main():
    obs = pd.read_parquet(W / 'effective_query_spectra.parquet',
                          columns=['molecule_id', 'adduct', 'ionization_mode'])
    lab = json.loads((ROOT / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    truth = {m: (v[0], v[1]) for m, v in lab.items()}  # molecule_id -> (metric key, panel)
    print(f'panel: {len(truth)} molecules | spectra rows {len(obs)}')

    # --- 1. coverage and cause -------------------------------------------------
    cause, covered = {}, set()
    for m, g in obs.groupby('molecule_id'):
        ad = set(g.adduct.astype(str))
        modes = set(g.ionization_mode.astype(str).str.lower())
        if ad & ICE_ADDUCTS:
            covered.add(m)
            cause[m] = 'covered'
        elif not (modes & {'positive', 'pos', '+'}):
            cause[m] = 'negative mode only'
        else:
            cause[m] = 'positive but adduct not simulable: ' + ','.join(sorted(ad))
    blind = [m for m in truth if cause.get(m, 'no spectrum') != 'covered']
    print(f'\ncovered by the ICE/GL rule: {len(covered & set(truth))} of {len(truth)} | blind {len(blind)}')
    print('replay counts for comparison: n_ice_scored 558, n_gl_scored 571, n_neg_fused 33')
    c = Counter('no spectrum' if m not in cause else
                (cause[m] if cause[m].startswith(('negative', 'no')) else 'adduct not simulable')
                for m in blind)
    for k, v in c.most_common():
        print(f'  {k}: {v}')
    adducts_blind = Counter(a for m in blind for a in
                            obs.loc[obs.molecule_id == m, 'adduct'].astype(str).unique())
    print('  adducts seen in blind molecules:', dict(adducts_blind.most_common(8)))

    # --- 2. MRR and top-1, blind vs covered, on the 357 clean ------------------
    sub = pd.read_csv(W / 'submission.csv', dtype=str, keep_default_na=False)
    lists = {m: s.split(';') for m, s in sub.iloc[:, :2].values}
    clean = {m for m, (_, panel) in truth.items() if str(panel).lower() not in ('np250', 'np', 'nonpanel')}
    print(f'\nclean subset used: {len(clean)}')
    for tag, group in (('blind', [m for m in blind if m in clean]),
                       ('covered', [m for m in clean if m not in set(blind)])):
        rr, hit, n = 0., 0, 0
        for m in group:
            if m not in lists:
                continue
            n += 1
            keys = [p7.mk(s) for s in lists[m][:25]]
            tk = truth[m][0]
            if tk in keys:
                r = keys.index(tk) + 1
                rr += 1. / r
                hit += r == 1
        if n:
            print(f'  {tag:8s} n={n:3d} | MRR@25 {rr / n:.5f} | top-1 {hit}/{n} = {hit / n:.3f}')

    # --- 3. negative mode in the visible test ---------------------------------
    test = None
    for cand in (ROOT / 'exp100/pod2/test.parquet', ROOT / 'exp98/test.parquet', ROOT / 'data/test.parquet'):
        if cand.exists():
            test = pd.read_parquet(cand)
            print(f'\ntest file: {cand.name} | rows {len(test)} | columns {list(test.columns)[:8]}')
            break
    if test is None:
        print('\ntest.parquet not found locally - negative-mode fraction not measured')
        return
    col = next((c for c in test.columns if 'ioniz' in c or c == 'mode'), None)
    adc = next((c for c in test.columns if 'adduct' in c), None)
    mid = next((c for c in test.columns if 'molecule' in c), test.columns[0])
    if col:
        neg = test[col].astype(str).str.lower().str.startswith('neg')
        print(f'  spectra in negative mode: {int(neg.sum())} of {len(test)} = {neg.mean():.3f}')
        nm = test.loc[neg, mid].nunique()
        print(f'  molecules with any negative spectrum: {nm} of {test[mid].nunique()}')
        allneg = test.groupby(mid)[col].apply(lambda s: s.astype(str).str.lower().str.startswith('neg').all())
        print(f'  molecules ONLY in negative mode: {int(allneg.sum())} of {len(allneg)}')
    if adc:
        print('  adducts in test:', dict(Counter(test[adc].astype(str)).most_common(8)))


if __name__ == '__main__':
    main()
