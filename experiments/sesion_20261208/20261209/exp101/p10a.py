"""EXP101 P-10a (snapshots of the RunPod replay, no new run): on the 0.532 without VT and STRAT (exp100/out/w_novt),
  C2 off     : submission_arm1 with the pre-C2 leader put back where C2 swapped rank 1 (pre_c2probe vs pre_neon17);
  Iter17 off : submission_pre_neon17 vs submission_base0531 (Iter17 = cosmorin's ranks 2-25 fusion; measured at the
               base0531 level because our FRNet layer is built on the Iter17 output).
Each also with the popularity prior on ranks 2-25 (w=0.3) applied to both sides. Panels: 294, 63, 357 (=294+63), NP-250."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402
import h3b  # noqa: E402

W = ROOT / 'exp100/out/w_novt'


def rd(f):
    d = pd.read_csv(W / f, dtype=str, keep_default_na=False)
    return {m: s.split(';') for m, s in d.iloc[:, :2].values if m in p7.LAB}


def keys(S):
    return [p7.mk(x) for x in S[:25]]


def prior(K):
    return h3b.rerank(K, [p7.P['pop'].get(k, np.nan) if k else np.nan for k in K], 0.3)


def compare(A, B, name, rng, out):
    for pr in (False, True):
        ra, rb = {}, {}
        for m in A:
            t = p7.LAB[m][0]
            ka, kb = keys(A[m]), keys(B[m])
            if pr:
                ka, kb = prior(ka), prior(kb)
            ra[m], rb[m] = p7.rr(ka, t), p7.rr(kb, t)
        rec = {}
        for g, gs in (('p294', {'p294'}), ('p63', {'p63'}), ('p357', {'p294', 'p63'}), ('np250', {'np250'})):
            ms = [m for m in A if p7.LAB[m][1] in gs]
            x = np.array([ra[m] for m in ms]); y = np.array([rb[m] for m in ms]); d = y - x
            rec[g] = dict(ref=round(x.mean(), 4), new=round(y.mean(), 4), d=round(d.mean(), 4), ci=p7.ci(d, rng),
                          gained=int(((y == 1) & (x < 1)).sum()), lost=int(((x == 1) & (y < 1)).sum()))
        k = name + ('+prior' if pr else '')
        out[k] = rec
        print(k, ' | '.join(f"{g} {v['ref']}->{v['new']} d={v['d']:+.4f} {v['ci']} +{v['gained']}/-{v['lost']}" for g, v in rec.items()))


def main():
    rng = np.random.default_rng(9001)
    arm1, pre, post, b531, n17 = (rd(f) for f in ('submission_arm1.csv', 'submission_pre_c2probe.csv', 'submission_pre_neon17.csv',
                                                    'submission_base0531.csv', 'submission_pre_neon17.csv'))
    c2off, fired = {}, 0
    for m, L in arm1.items():
        if pre[m][0] != post[m][0]:
            fired += 1
            c2off[m] = [pre[m][0]] + [x for x in L if x != pre[m][0]]
        else:
            c2off[m] = L
    print('C2 fired on', fired)
    out = {'c2_fired': fired}
    compare(arm1, c2off, 'C2off_vs_arm1', rng, out)
    compare(b531, n17, 'Iter17off_vs_base0531', rng, out)
    (HERE / 'p10a.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
