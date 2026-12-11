"""EXP101 P-1: STRAT_ON=False vs True on the 0.531 lineage, from the per-stage snapshots of our replays.
STRAT (cell 38) gives the 'weak' group its pre_overlay list. With STRAT off the list after cell 38 is
submission_pre_strat.csv; cell 40 (C2 neural rank-1 swap) is then re-applied: where it fired in the real run
(replay_ranked top1 != replay_before_rank1 top1), the challenger goes first and the previous leader second.
Cases where STRAT changed the list AND C2 fired are flagged (approximation)."""
import json, sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key  # noqa: E402
SETS = {'rypar': ('exp03/panel', 'exp03/base531/results', 'p294'),
        'ciead': ('exp03/panel/ciead', 'exp03/base531/ciead/results', 'p294'),
        'myco': ('exp07/myco_panel', 'exp07/base531/results', 'p294'),
        'np250': ('exp92', 'exp92/np_out', 'np250'),
        'mfsa': ('exp29', 'exp87/p63_out', 'p63'), 'mycoext': ('exp83/panel', 'exp87/p63_out', 'p63')}


@lru_cache(None)
def mk(s):
    try:
        return metric_key(s)
    except Exception:  # noqa: BLE001
        return None


def rd(d, f):
    p = ROOT / d / f
    return dict(pd.read_csv(p, dtype=str, keep_default_na=False).iloc[:, :2].values) if p.exists() else None


def main():
    rows = []
    for name, (ld, d, g) in SETS.items():
        lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((ROOT / ld / 'labels.json').read_bytes())}
        fin = rd(d, 'replay_ranked.csv') or rd(d, 'submission_base0531.csv')
        pre = rd(d, 'submission_pre_strat.csv')
        bef = rd(d, 'replay_before_rank1.csv') or rd(d, 'submission_pre_c2probe.csv')
        if not (fin and pre and bef):
            print('skip', name, bool(fin), bool(pre), bool(bef)); continue
        for m, t in lab.items():
            if m not in fin:
                continue
            F = fin[m].split(';'); P = pre[m].split(';'); B = bef[m].split(';')
            fired = F[0] != B[0]
            strat_changed = P != B
            N = list(P)
            if fired:
                N = [F[0]] + [x for x in N if x != F[0]]
            kf = [mk(x) for x in F[:25]]; kn = [mk(x) for x in N[:25]]
            rr = lambda k: 1 / (k.index(t) + 1) if t in k else 0.0  # noqa: E731
            rows.append(dict(set=name, group=g, mid=m, rr_on=rr(kf), rr_off=rr(kn), top1_on=kf[0] == t, top1_off=kn[0] == t,
                             fired=fired, strat_changed=strat_changed, approx=fired and strat_changed))
    X = pd.DataFrame(rows)
    X.to_csv(Path(__file__).with_name('p1_rows.csv'), index=False)
    rng = np.random.default_rng(9001)
    res = {}
    for g, x in X.groupby('group'):
        d = (x.rr_off - x.rr_on).to_numpy()
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        res[g] = dict(n=len(x), mrr_on=round(x.rr_on.mean(), 4), mrr_off=round(x.rr_off.mean(), 4), dmrr_off_minus_on=round(d.mean(), 4),
                      ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                      top1_gained=int((~x.top1_on & x.top1_off).sum()), top1_lost=int((x.top1_on & ~x.top1_off).sum()),
                      strat_changed=int(x.strat_changed.sum()), approx_cases=int(x.approx.sum()))
    Path(__file__).with_name('p1.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
