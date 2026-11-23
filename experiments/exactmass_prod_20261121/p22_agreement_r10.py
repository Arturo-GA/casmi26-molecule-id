"""P22 (exploratory): does the documentation rule get more precise when a second, independent opinion agrees?

Real pipeline lists (R10, class-2-like = the answer carries no spectral-library flag, n=457), kit-only neural rank.
Base rule A (the probe): no library hit, documented leader, documented challenger without the flag among the first 5,
leader = argmax 1/(3+b) + 0.25/(3+n) + 0.5*pop/20.
Variants add one condition on the neural rank n of the kit scorer (which did not decide the base order):
  N1  the challenger's neural rank is better than the leader's
  N2  the challenger is in the neural top 3
  N3  the leader is NOT the neural top 1
  N4  N1 and the challenger has pop >= 4
Also the complement of N1 (moves that N1 removes), to see where the wrong moves are.

    .cache/casmi-gpu/Scripts/python.exe -I -X utf8 -B experiments/exactmass_prod_20261121/p22_agreement_r10.py
Output: results/p22_agreement_r10.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
R10 = HERE.parent / 'r10_r8_confirmation_0479_gpu'
EXT = HERE.parents[1] / 'research' / 'external' / 'pubchem_popularity_prior'
sys.path.insert(0, str(HERE))
import rankfuse as RF  # noqa: E402
import p17_r10_pop as P17  # noqa: E402


def main():
    ev = pd.read_parquet(R10 / 'output' / 'neural_candidate_features.parquet',
                         columns=['molecule_id', 'smiles', 'metric_key', 'baseline_rank', 'library_max', 'neural_score'])
    labels = {d['molecule_id']: d for d in json.load(open(R10 / 'upload' / 'labels.json'))}
    ptab = pd.read_csv(EXT / 'pool_popularity.csv', usecols=['inchikey14', 'pop', 'src_spectral_library']).groupby('inchikey14').max()
    keys = set(ev.metric_key.astype(str)) | {d['key'] for d in labels.values()}
    tier = P17.tier_pop(keys - set(ptab.index))
    pop = {**tier, **ptab['pop'].to_dict()}
    ref = set(ptab.index[ptab.src_spectral_library > 0]) | set(P17.TIER_SPEC)
    rows = []
    for mid, g in ev.groupby('molecule_id', sort=False):
        g = g.sort_values('baseline_rank', kind='stable')
        b = np.arange(1, len(g) + 1, dtype=float)
        n = RF.stable_rank(RF.zscore(g.neural_score.values.astype(float))).astype(float)
        k = g.metric_key.values
        lead = int(np.argmax(1 / (3 + b) + 0.25 / (3 + n)))
        order = np.r_[lead, np.delete(np.arange(len(g)), lead)]
        tkey = labels[mid]['key']
        t = np.flatnonzero(k[order] == tkey)
        rows.append(dict(b=b[order], n=n[order], pop=np.array([pop.get(x, 0.0) for x in k[order]]), known=np.array([x in pop for x in k[order]]),
                         flag=np.array([x in ref for x in k[order]]), ti=int(t[0]) if len(t) else -1, lib=float(g.library_max.max()),
                         t_flag=tkey in ref, split=labels[mid]['split']))
    c2 = np.array([not r['t_flag'] for r in rows])
    conds = {
        'A (probe rule)': lambda r, c: True,
        'N1 challenger neural rank better than the leader': lambda r, c: r['n'][c] < r['n'][0],
        'N2 challenger in the neural top 3': lambda r, c: r['n'][c] <= 3,
        'N3 leader is not the neural top 1': lambda r, c: r['n'][0] > 1,
        'N4 N1 and challenger pop >= 4': lambda r, c: r['n'][c] < r['n'][0] and r['pop'][c] >= 4,
        'not N1 (moves that N1 removes)': lambda r, c: not (r['n'][c] < r['n'][0]),
    }
    res = {}
    print(f'R10 class-2-like n={int(c2.sum())}; kit-only neural rank; mu 0.5, first 5')
    for name, cond in conds.items():
        d = np.zeros(len(rows))
        mv = np.zeros(len(rows), bool)
        rt = np.zeros(len(rows), bool)
        wr = np.zeros(len(rows), bool)
        for i, r in enumerate(rows):
            if r['lib'] >= 0.78 or not r['known'][0]:
                continue
            b, n, pp = r['b'], r['n'], r['pop']
            elig = r['known'] & ~r['flag'] & (b <= 5)
            elig[0] = False
            if not elig.any():
                continue
            s = 1 / (3 + b) + 0.25 / (3 + n) + 0.5 * pp / 20.0
            c = int(np.argmax(np.where(elig, s, -np.inf)))
            if not (s[c] > s[0]) or not cond(r, c):
                continue
            mv[i] = True
            ti = r['ti']
            if ti < 0:
                continue
            rest = 1 / (3 + b) + 0.75 / (3 + n) + 0.12 * pp / 20.0

            def rr(ld):
                if ti == ld:
                    return 1.0
                m = np.ones(len(rest), bool)
                m[ld] = False
                return 1.0 / (2 + int((rest[m] > rest[ti] + 1e-12).sum()))
            d[i] = rr(c) - rr(0)
            rt[i] = ti == c
            wr[i] = ti == 0
        dd, ci = RF.paired_ci(d[c2])
        res[name] = dict(delta=dd, ci95=ci, moved=int(mv[c2].sum()), right=int(rt[c2].sum()), wrong=int(wr[c2].sum()))
        print(f"  {name:50s} {dd:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] | moved {int(mv[c2].sum()):3d} right {int(rt[c2].sum()):3d} wrong {int(wr[c2].sum()):3d}")
    (OUT / 'p22_agreement_r10.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
