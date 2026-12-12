"""EXP102: leakage control for the negative-adduct test - are the blind truths inside MassSpecGym?

ICEBERG and GLACIER were trained on MassSpecGym, so any gain concentrated on truths that MSG already
contains is memorisation, not generalisation. This crosses the 49 blind panel truths (and the 15 clean
ones) against the WHOLE MassSpecGym 1.5 table, every fold, by InChIKey14 - the same key the metric uses.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402

MSG = ROOT / 'research_wide/leaders_1208/above_0531/MassSpecGym1.5.tsv'
W = ROOT / 'exp100/out/w_base'
ICE_ADDUCTS = {'[M+H]+', '[M+Na]+'}


def msg_keys():
    keys, folds = set(), {}
    with MSG.open(encoding='utf-8', newline='') as fh:
        rd = csv.DictReader(fh, delimiter='\t')
        for row in rd:
            k = (row.get('inchikey') or '')[:14]
            if len(k) == 14:
                keys.add(k)
                folds.setdefault(k, set()).add(row.get('fold') or '?')
    return keys, folds


def main():
    lab = json.loads((ROOT / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    truth = {m: (v[0], v[1]) for m, v in lab.items()}
    obs = pd.read_parquet(W / 'effective_query_spectra.parquet',
                          columns=['molecule_id', 'adduct', 'ionization_mode'])
    blind, neg_only = [], []
    for m, g in obs.groupby('molecule_id'):
        if m not in truth:
            continue
        ad = set(g.adduct.astype(str))
        if ad & ICE_ADDUCTS:
            continue
        blind.append(m)
        if not (set(g.ionization_mode.astype(str).str.lower()) & {'positive', 'pos', '+'}):
            neg_only.append(m)
    clean = {m for m, (_, panel) in truth.items() if str(panel).lower() not in ('np250', 'np', 'nonpanel')}
    print(f'blind {len(blind)} | of those negative-mode-only {len(neg_only)} | clean blind {len(set(blind) & clean)}')

    keys, folds = msg_keys()
    print(f'MassSpecGym 1.5: {len(keys)} distinct InChIKey14 over every fold')

    sub = pd.read_csv(W / 'submission.csv', dtype=str, keep_default_na=False)
    lists = {m: s.split(';') for m, s in sub.iloc[:, :2].values}

    def report(tag, group):
        inn = [m for m in group if truth[m][0] in keys]
        out = [m for m in group if truth[m][0] not in keys]
        print(f'\n{tag}: n={len(group)} | in MSG {len(inn)} | outside MSG {len(out)}')
        for lbl, grp in (('in MSG', inn), ('outside MSG', out)):
            rr, hit, n = 0., 0, 0
            for m in grp:
                if m not in lists:
                    continue
                n += 1
                ks = [p7.mk(s) for s in lists[m][:25]]
                if truth[m][0] in ks:
                    r = ks.index(truth[m][0]) + 1
                    rr += 1. / r
                    hit += r == 1
            if n:
                print(f'   {lbl:12s} n={n:3d} | MRR@25 {rr / n:.5f} | top-1 {hit}/{n}')
        if inn:
            fs = {}
            for m in inn:
                for f in folds.get(truth[m][0], ()):
                    fs[f] = fs.get(f, 0) + 1
            print(f'   folds of the MSG hits: {fs}')
        return inn, out

    report('all 49 blind', blind)
    report('15 clean blind', [m for m in blind if m in clean])
    report('33 negative-mode-only', neg_only)
    # baseline for contrast: the covered clean lists
    cov_clean = [m for m in clean if m not in set(blind)]
    inn, out = report('342 covered clean (contrast)', cov_clean)
    print(f'\nshare of covered clean truths inside MSG: {len(inn)}/{len(inn) + len(out)} = '
          f'{len(inn) / max(1, len(inn) + len(out)):.3f}')


if __name__ == '__main__':
    main()
