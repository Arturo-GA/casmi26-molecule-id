"""ICE-TIMS control: is the gain specific to the timsTOF fine-tuned model, or does re-fusing ANY forward-model score
into the tail of the final list help? Same R10 lists, same fusion, but with the scores the pipeline already computed
for its own (not fine-tuned) ICEBERG and GLACIER (columns `ice` and `gl` of neural_candidate_features.parquet).

    .venv\\Scripts\\python.exe -I -X utf8 experiments\\ice_tims_20261123\\control_pipeline_ice.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from score import R10, RES, ci, lists_of, load, rerank

HERE = Path(__file__).resolve().parent


def main():
    keys = json.load(open(R10 / 'post_run_candidate_keys.json'))
    labels = {d['molecule_id']: d for d in json.load(open(R10 / 'upload' / 'labels.json'))}
    ev = pd.read_parquet(R10 / 'output' / 'neural_candidate_features.parquet', columns=['molecule_id', 'metric_key', 'ice', 'gl', 'neural_score'])
    feat = {(m, k): (i, g, n) for m, k, i, g, n in zip(ev.molecule_id, ev.metric_key, ev.ice, ev.gl, ev.neural_score)}
    L = lists_of(load(['a_n25_ft3']))
    mols = sorted(L)
    tp, cols = {}, {}
    for m in mols:
        tims, sm = L[m]
        ks = [keys.get(s) for s in sm]
        k = labels[m]['key']
        pos = [i for i, x in enumerate(ks) if x == k]
        tp[m] = pos[0] if pos else None
        f = [feat.get((m, x), (np.nan, np.nan, np.nan)) for x in ks]
        cols[m] = dict(tims=tims, ice=np.array([x[0] for x in f], float), gl=np.array([x[1] for x in f], float),
                       neural=np.array([x[2] for x in f], float))
    cov = {c: float(np.mean([np.isfinite(cols[m][c]).mean() for m in mols])) for c in ('tims', 'ice', 'gl', 'neural')}
    print('coverage of each score over the csv candidates:', {k: round(v, 3) for k, v in cov.items()})
    conf = np.array([labels[m]['split'] == 'confirmation' for m in mols])
    base = np.array([0.0 if tp[m] is None else 1.0 / (tp[m] + 1) for m in mols])
    out = {}
    for name in ('tims', 'ice', 'gl', 'neural', 'gl_or_ice', 'tims+gl_or_ice'):
        for n, w in ((10, 0.5), (25, 0.5), (25, 1.0)):
            new = []
            for m in mols:
                c = cols[m]
                if name == 'gl_or_ice':
                    # the pipeline's own convention: GLACIER first, ICEBERG where GLACIER has no score (ranks, not raw scores)
                    v = np.where(np.isfinite(c['gl']), c['gl'], c['ice'])
                elif name == 'tims+gl_or_ice':
                    a = pd.Series(c['tims']).rank().to_numpy()
                    b = pd.Series(np.where(np.isfinite(c['gl']), c['gl'], c['ice'])).rank().to_numpy()
                    v = np.where(np.isfinite(a) & np.isfinite(b), (a + b) / 2, np.where(np.isfinite(a), a, np.nan))
                else:
                    v = c[name]
                o = rerank(v, n, w, 'safe')
                new.append(0.0 if tp[m] is None else 1.0 / (int(np.flatnonzero(o == tp[m])[0]) + 1))
            dl = np.array(new) - base
            r = dict(delta=float(dl.mean()), ci=ci(dl), delta_conf=float(dl[conf].mean()), ci_conf=ci(dl[conf]),
                     up=int((dl > 1e-9).sum()), down=int((dl < -1e-9).sum()))
            out[f'{name}|N{n}|w{w}'] = r
            print(f"  safe {name:15s} N {n:2d} w {w:<4} | {r['delta']:+.4f} [{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}] | confirmation {r['delta_conf']:+.4f} "
                  f"[{r['ci_conf'][0]:+.4f},{r['ci_conf'][1]:+.4f}] | up/down {r['up']}/{r['down']}")
    (RES / 'control_pipeline_ice.json').write_text(json.dumps(dict(coverage=cov, rows=out), indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
