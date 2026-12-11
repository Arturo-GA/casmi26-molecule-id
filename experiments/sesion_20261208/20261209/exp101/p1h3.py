"""EXP101: P-1 (STRAT off) + H-3b (popularity prior on ranks 2-25, w=0.3/0.5), combined, on the 294 and the 250 NP."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import p1
import h3b

ROOT = Path(__file__).resolve().parents[1]


def main():
    pop = pd.read_csv('C:/casmi_data/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior/pool_popularity.csv',
                      usecols=['inchikey14', 'pop']).groupby('inchikey14')['pop'].max().to_dict()
    rows = []
    for name, (ld, d, g) in p1.SETS.items():
        lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((ROOT / ld / 'labels.json').read_bytes())}
        fin = p1.rd(d, 'replay_ranked.csv') or p1.rd(d, 'submission_base0531.csv')
        pre = p1.rd(d, 'submission_pre_strat.csv')
        bef = p1.rd(d, 'replay_before_rank1.csv') or p1.rd(d, 'submission_pre_c2probe.csv')
        if not (fin and pre and bef):
            continue
        for m, t in lab.items():
            if m not in fin:
                continue
            F = fin[m].split(';'); P = pre[m].split(';'); B = bef[m].split(';')
            N = list(P)
            if F[0] != B[0]:
                N = [F[0]] + [x for x in N if x != F[0]]
            kf = [p1.mk(x) for x in F[:25]]; kn = [p1.mk(x) for x in N[:25]]
            rr = lambda k: 1 / (k.index(t) + 1) if t in k else 0.0  # noqa: E731
            rec = dict(group=g, on=rr(kf), off=rr(kn))
            for w in (0.3, 0.5):
                rec[f'on_prior{w}'] = rr(h3b.rerank(kf, [pop.get(k, np.nan) for k in kf], w))
                rec[f'off_prior{w}'] = rr(h3b.rerank(kn, [pop.get(k, np.nan) for k in kn], w))
            rows.append(rec)
    X = pd.DataFrame(rows)
    rng = np.random.default_rng(9001)
    res = {}
    for g, x in X.groupby('group'):
        r = {'n': len(x), 'mrr_on': round(x.on.mean(), 4)}
        for c in ['off', 'on_prior0.3', 'off_prior0.3', 'on_prior0.5', 'off_prior0.5']:
            dd = (x[c] - x.on).to_numpy()
            bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)]
            r[c] = dict(mrr=round(x[c].mean(), 4), d=round(dd.mean(), 4),
                        ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)])
        res[g] = r
    Path(__file__).with_name('p1h3.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
