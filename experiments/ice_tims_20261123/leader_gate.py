"""ICE-TIMS: can two forward models that agree move the LEADER with precision? (R10 real lists, clean)

Scores per candidate: tims = timsTOF fine-tuned ICEBERG (pod); glice = the pipeline's own GLACIER, ICEBERG where
GLACIER has no score. A challenger takes the first place only when BOTH put it first among the first N and both put
the current leader at rank >= R. Thresholds are chosen on calibration (128) and read on confirmation (384).

    .venv\\Scripts\\python.exe -X utf8 leader_gate.py        (from this folder)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from score import R10, RES, ci, lists_of, load

HERE = Path(__file__).resolve().parent


def ranks_desc(v):
    """1 = best; NaN stays NaN."""
    r = np.full(len(v), np.nan)
    fin = np.flatnonzero(np.isfinite(v))
    r[fin[np.argsort(-v[fin], kind='stable')]] = np.arange(1, len(fin) + 1)
    return r


def main():
    keys = json.load(open(R10 / 'post_run_candidate_keys.json'))
    labels = {d['molecule_id']: d for d in json.load(open(R10 / 'upload' / 'labels.json'))}
    ev = pd.read_parquet(R10 / 'output' / 'neural_candidate_features.parquet', columns=['molecule_id', 'metric_key', 'ice', 'gl', 'library_max'])
    feat = {(m, k): (i, g, lm) for m, k, i, g, lm in zip(ev.molecule_id, ev.metric_key, ev.ice, ev.gl, ev.library_max)}
    two = load(['a_n25_ft3', 'a_n25_ft2'])
    L3 = lists_of(load(['a_n25_ft3']))
    L2 = lists_of(two) if two is not None else None
    mols = sorted(L3)
    rows = []
    for m in mols:
        tims, sm = L3[m]
        ks = [keys.get(s) for s in sm]
        k = labels[m]['key']
        pos = [i for i, x in enumerate(ks) if x == k]
        f = [feat.get((m, x), (np.nan, np.nan, np.nan)) for x in ks]
        gl = np.array([x[1] for x in f], float)
        ic = np.array([x[0] for x in f], float)
        rows.append(dict(m=m, tp=pos[0] if pos else None, tims=tims, both=(L2[m][0] if L2 else None),
                         glice=np.where(np.isfinite(gl), gl, ic), lib=f[0][2], conf=labels[m]['split'] == 'confirmation'))
    base = np.array([0.0 if r['tp'] is None else 1.0 / (r['tp'] + 1) for r in rows])
    conf = np.array([r['conf'] for r in rows])
    out = {}
    for src in (('tims',) if L2 is None else ('tims', 'both')):
        res = []
        for n in (3, 5, 10):
            for r_lead in (2, 3, 4, 5):
                for need_gl in (True, False):
                    new, moved, good, bad = base.copy(), np.zeros(len(rows), bool), 0, 0
                    for i, r in enumerate(rows):
                        a = ranks_desc(np.asarray(r[src], float)[:n])
                        b = ranks_desc(r['glice'][:n])
                        if not np.isfinite(a[0]) or a[0] < r_lead:
                            continue
                        ch = int(np.nanargmin(a))
                        if ch == 0:
                            continue
                        if need_gl and not (np.isfinite(b[ch]) and b[ch] == 1 and np.isfinite(b[0]) and b[0] >= r_lead):
                            continue
                        moved[i] = True
                        tp = r['tp']
                        if tp is None:
                            continue
                        if tp == ch:
                            new[i] = 1.0; good += 1
                        elif tp == 0:
                            new[i] = 0.5; bad += 1
                        elif tp < ch:
                            new[i] = 1.0 / (tp + 2)          # everything above the challenger shifts one place down
                    dl = new - base
                    res.append(dict(src=src, n=n, r_lead=r_lead, need_gl=need_gl, moved=int(moved.sum()), good=good, bad=bad,
                                    delta=float(dl.mean()), ci=ci(dl), cal=float(dl[~conf].mean()), conf=float(dl[conf].mean()), ci_conf=ci(dl[conf]),
                                    moved_conf=int(moved[conf].sum()),
                                    good_conf=int(sum(1 for i, r in enumerate(rows) if conf[i] and moved[i] and new[i] == 1.0 and base[i] < 1)),
                                    bad_conf=int(sum(1 for i, r in enumerate(rows) if conf[i] and moved[i] and base[i] == 1.0))))
        res.sort(key=lambda r: -r['cal'])
        print(f'\n== leader gate with {src}: best on calibration first')
        for r in res[:10]:
            print(f"  N {r['n']:2d} leader rank >= {r['r_lead']} need_gl {str(r['need_gl']):5s} | moved {r['moved']:3d} (+{r['good']}/-{r['bad']}) | all {r['delta']:+.4f} "
                  f"[{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}] | cal {r['cal']:+.4f} | conf {r['conf']:+.4f} [{r['ci_conf'][0]:+.4f},{r['ci_conf'][1]:+.4f}] "
                  f"moved {r['moved_conf']} (+{r['good_conf']}/-{r['bad_conf']})")
        out[src] = res
    (RES / 'leader_gate.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
