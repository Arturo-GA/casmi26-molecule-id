"""P21c (exploratory): threshold forms of the documentation rule on the REAL pipeline lists (R10) and their risk profile.

Rules (all: no library hit < 0.78, leader and challenger documented, challenger without the spectral-library flag):
  A  linear, the probe already submitted: argmax 1/(3+b) + 0.25/(3+n) + 0.5*pop/20 among the first 5
  B  threshold: best documented challenger among the first K with pop >= P and pop - leader pop >= D
R10 with the kit-only neural rank (the HR model is being dropped) and documentation from pool + PubChem tier.
Also, on the large bench of P21, the outcome of each rule by the documentation of the ANSWER (class-2-like natural
products): where the rule gains and where it would lose if the test answers were poorly documented.

    .cache/casmi-gpu/Scripts/python.exe -I -X utf8 -B experiments/exactmass_prod_20261121/p21c_rules_r10.py
Output: results/p21c_rules_r10.json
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

RULES = {'A linear mu 0.5, first 5': ('lin', 0.5, 5), 'B pop>=5 gap>=4 first 5': ('thr', 5, 4, 5), 'B pop>=5 gap>=2 first 5': ('thr', 5, 2, 5),
         'B pop>=3 gap>=1 first 5': ('thr', 3, 1, 5), 'B pop>=4 gap>=3 first 3': ('thr', 4, 3, 3), 'B pop>=8 gap>=4 first 5': ('thr', 8, 4, 5),
         'B pop>=5 gap>=4 first 3': ('thr', 5, 4, 3), 'B pop>=6 gap>=3 first 5': ('thr', 6, 3, 5)}


def pick(rule, b, n, pop, known, flag):
    """index of the new leader (0 = the public leader stays). Arrays are in base order; index 0 is the public leader."""
    if not known[0]:
        return 0
    k = rule[-1]
    elig = known & ~flag & (b <= k)
    elig[0] = False
    if not elig.any():
        return 0
    if rule[0] == 'lin':
        s = 1 / (3 + b) + 0.25 / (3 + n) + rule[1] * pop / 20.0
        c = int(np.argmax(np.where(elig, s, -np.inf)))
        return c if s[c] > s[0] else 0
    c = int(np.argmax(np.where(elig, pop, -np.inf)))
    return c if (pop[c] >= rule[1] and pop[c] - pop[0] >= rule[2]) else 0


def main():
    ev = pd.read_parquet(R10 / 'output' / 'neural_candidate_features.parquet',
                         columns=['molecule_id', 'smiles', 'metric_key', 'baseline_rank', 'library_max', 'neural_score'])
    labels = {d['molecule_id']: d for d in json.load(open(R10 / 'upload' / 'labels.json'))}
    ptab = pd.read_csv(EXT / 'pool_popularity.csv', usecols=['inchikey14', 'pop', 'src_spectral_library', 'np_coconut', 'np_lotus']).groupby('inchikey14').max()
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
        # reorder so that index 0 is the public (consensus) leader
        lead = int(np.argmax(1 / (3 + b) + 0.25 / (3 + n)))
        order = np.r_[lead, np.delete(np.arange(len(g)), lead)]
        tkey = labels[mid]['key']
        t = np.flatnonzero(k[order] == tkey)
        rows.append(dict(b=b[order], n=n[order], pop=np.array([pop.get(x, 0.0) for x in k[order]]), known=np.array([x in pop for x in k[order]]),
                         flag=np.array([x in ref for x in k[order]]), ti=int(t[0]) if len(t) else -1, lib=float(g.library_max.max()),
                         t_flag=tkey in ref, split=labels[mid]['split']))
    c2 = np.array([not r['t_flag'] for r in rows])
    conf = np.array([r['split'] == 'confirmation' for r in rows])
    res = {'r10': {}}
    print(f'R10: {len(rows)} molecules, class-2-like (answer without the spectral flag) {int(c2.sum())}; kit-only neural rank')
    for name, rule in RULES.items():
        d = np.zeros(len(rows))
        mv = np.zeros(len(rows), bool)
        rt = np.zeros(len(rows), bool)
        wr = np.zeros(len(rows), bool)
        for i, r in enumerate(rows):
            if r['lib'] >= 0.78:
                continue
            c = pick(rule, r['b'], r['n'], r['pop'], r['known'], r['flag'])
            if c == 0:
                continue
            mv[i] = True
            ti = r['ti']
            if ti < 0:
                continue
            rest = 1 / (3 + r['b']) + 0.75 / (3 + r['n']) + 0.12 * r['pop'] / 20.0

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
        dc, cic = RF.paired_ci(d[c2 & conf])
        res['r10'][name] = dict(delta=dd, ci95=ci, confirmation=dc, confirmation_ci=cic, moved=int(mv[c2].sum()), right=int(rt[c2].sum()), wrong=int(wr[c2].sum()))
        print(f"  {name:28s} class-2-like {dd:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] | confirmation {dc:+.4f} [{cic[0]:+.4f},{cic[1]:+.4f}] | "
              f"moved {int(mv[c2].sum()):3d} right {int(rt[c2].sum()):3d} wrong {int(wr[c2].sum()):3d}")
    # large bench: outcome by the documentation of the answer, class-2-like natural products
    C = pd.read_parquet(OUT / 'p21b_cases.parquet')
    S = C[(~C.t_flag) & C.t_known & C.t_np & (C.c_rank > 0)]
    print(f'large bench, class-2-like natural products with an eligible challenger: {len(S)} (base order = HR ranking; challenger = best documented of the first 5)')
    res['bench_np'] = {}
    for name, rule in RULES.items():
        if rule[0] != 'thr':
            continue
        fire = (S.c_pop >= rule[1]) & (S.gap >= rule[2]) & (S.c_rank <= rule[3])
        line = []
        res['bench_np'][name] = {}
        for a, b in ((0, 3), (3, 5), (5, 8), (8, 99)):
            m = fire & (S.t_pop >= a) & (S.t_pop < b)
            n_band = int(((S.t_pop >= a) & (S.t_pop < b)).sum())
            rt, wr = int((m & S.right).sum()), int((m & S.wrong).sum())
            res['bench_np'][name][f'answer pop {a}-{b}'] = dict(n=n_band, right=rt, wrong=wr)
            line.append(f'pop {a}-{b if b < 99 else ""}: {rt}/{wr} of {n_band}')
        print(f'  {name:28s} right/wrong by the answer documentation | ' + ' | '.join(line))
    (OUT / 'p21c_rules_r10.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
