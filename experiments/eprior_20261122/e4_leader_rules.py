"""E4 (exploratory): when is a leader change safe?  Bench: enveda-180 evaluation molecules, half B; the incoming
list is the top 25 of the public-recipe scorer (MRR 0.67, a stand-in for the pipeline's own order). Evidence that
may challenge the leader: the acquisition-profile likelihood (EPRIOR groups, weights of the adopted layer) and
the HR model's score. For each rule: how many leaders move, how many moves put the answer first ("right"), how
many remove an answer that was first ("wrong"), and the MRR@25 change.

    .cache/casmi-gpu/Scripts/python.exe -I -B experiments/eprior_20261122/e4_leader_rules.py HR_BENCH_NAME
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
PM = HERE.parent / 'exactmass_prod_20261121'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
sys.path.insert(0, str(HERE.parent / 'col_signals_20261120'))
from s3_fuse import hsplit  # noqa: E402

LAM = dict(ENERGY=0.35, SHAPE=0.25, ABS=0.45, RATIO=0.17)
GAMMA = 1.5


def main():
    name = sys.argv[1]
    df = pd.read_parquet(SRC / 's3_pairs_s9b.parquet', columns=['q', 'is_true', 'SPEC_KIT'] + list(LAM))
    df['HR'] = np.load(PM / 'results' / f'{name}_pairs.npy')
    qi = pd.read_parquet(SRC / 's3_queries_s7.parquet').set_index('q')
    half = pd.Series(np.where(qi.is_np, 'NP', [('A' if hsplit('ab' + s) < 0.5 else 'B') for s in qi.scaffold]), index=qi.index)
    df = df[half.reindex(df.q.values).values == 'B']
    df = df.sort_values(['q', 'SPEC_KIT'], ascending=[True, False], kind='stable')
    df['pos'] = df.groupby('q').cumcount()
    df = df[df.pos < 25]
    rows = []
    for q, g in df.groupby('q', sort=False):
        n = len(g)
        t = np.flatnonzero(g.is_true.values)
        ti = int(t[0]) if len(t) else -1
        ep = sum(LAM[k] * g[k].values for k in LAM)
        zhr = (g.HR.values - g.HR.values.mean()) / max(g.HR.values.std(), 1e-6)
        prior = -GAMMA * np.log(np.arange(1, n + 1))
        rows.append((ti, prior, ep, zhr))
    rules = {
        'leader kept (adopted EPRIOR)': lambda p, e, z: None,
        'EPRIOR free': lambda p, e, z: int(np.argmax(p + e)),
        'EPRIOR free, margin >= 1': lambda p, e, z: (lambda c: c if (p + e)[c] - (p + e)[0] >= 1.0 else 0)(int(np.argmax(p + e))),
        'EPRIOR free, margin >= 2': lambda p, e, z: (lambda c: c if (p + e)[c] - (p + e)[0] >= 2.0 else 0)(int(np.argmax(p + e))),
        'EPRIOR free and HR agrees': lambda p, e, z: (lambda c: c if z[c] > z[0] else 0)(int(np.argmax(p + e))),
        'EPRIOR free and HR agrees by 0.5 sd': lambda p, e, z: (lambda c: c if z[c] > z[0] + 0.5 else 0)(int(np.argmax(p + e))),
        'EPRIOR free and HR agrees by 1 sd': lambda p, e, z: (lambda c: c if z[c] > z[0] + 1.0 else 0)(int(np.argmax(p + e))),
        'HR top-1 takes the lead': lambda p, e, z: int(np.argmax(z)),
        'HR top-1 by 1 sd over the leader': lambda p, e, z: (lambda c: c if z[c] > z[0] + 1.0 else 0)(int(np.argmax(z))),
        'HR top-1 and EPRIOR prefers it to the leader': lambda p, e, z: (lambda c: c if e[c] > e[0] else 0)(int(np.argmax(z))),
        'HR top-1 by 1 sd and EPRIOR prefers it': lambda p, e, z: (lambda c: c if (z[c] > z[0] + 1.0 and e[c] > e[0]) else 0)(int(np.argmax(z))),
        'HR + EPRIOR fused (z + ll), free': lambda p, e, z: int(np.argmax(p + e + 1.0 * z)),
    }
    res = {}
    print(f'bench half B, lists from the public-recipe scorer: n={len(rows)}')
    for label, rule in rules.items():
        moved = right = wrong = 0
        d = []
        for ti, p, e, z in rows:
            base_rr = 1.0 / (ti + 1) if ti >= 0 else 0.0
            # ranks 2-25 are always re-ordered by the adopted layer (prior + EPRIOR), the rule only picks the leader
            s = (p + e).copy()
            c = rule(p, e, z)
            lead = 0 if c is None else c
            s[lead] = np.inf
            order = np.argsort(-s, kind='stable')
            rr = 1.0 / (int(np.flatnonzero(order == ti)[0]) + 1) if ti >= 0 else 0.0
            d.append(rr - base_rr)
            if lead != 0:
                moved += 1
                right += ti == lead
                wrong += ti == 0
        d = np.array(d)
        rng = np.random.default_rng(0)
        b = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
        res[label] = dict(moved=moved, right=int(right), wrong=int(wrong), delta=float(d.mean()), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])
        print(f'  {label:46s} moved {moved:5d} right {int(right):5d} wrong {int(wrong):5d} (ratio {right / max(wrong, 1):4.1f}) | MRR {d.mean():+.4f} [{np.percentile(b, 2.5):+.4f},{np.percentile(b, 97.5):+.4f}]')
    (OUT / 'e4_leader_rules.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
