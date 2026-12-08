"""Final isomer ranker IR2L for the protected isomer layer over the public 0.520 notebook (3-dic-2026).

Model evaluated in experiments/sigbench_20261202 (Enmiendas 16-17): LightGBM lambdarank (bench.LGB_PARAMS, 400 rounds)
on the 80 engine features (library features included) + fr_pub + RDKit NP-likeness + the BUN2 bundle
(bt_llr, bt_nb, btml_nb, fr_llr, fr_prec1, kn_w4, kn_max, kx_xiso), trained on the ISO rows (truth-formula candidates
of S2 queries with >= 2 members). For deployment it is refitted on the ISO rows of every panel (F and P), seeds 0-3
averaged. Writes datasets/casmi26-isolayer/model/: ir2l_seed{s}.txt, feature_spec.json.
Run: .venv\\Scripts\\python.exe submissions\\isolayer_0520\\train_ir2l.py
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / 'experiments' / 'sigbench_20261202'
sys.path.insert(0, str(EXP))
os.environ.setdefault('V3CODE', str(EXP / 'data' / 'code'))
import bench as B  # noqa: E402
from run_wave1 import iso_mask  # noqa: E402
from run_bundle import BUNDLES  # noqa: E402

OUT = ROOT / 'datasets' / 'casmi26-isolayer' / 'model'
SIG = EXP / 'data' / 'signals'
SEEDS = (0, 1, 2, 3)
ROUNDS = 400


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def main():
    import lightgbm as lgb
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    q, c, feats = B.load()
    pm = pd.read_parquet(SIG / 'np_rdkit.parquet').rename(columns={'np_rdkit': 'np_likeness'})
    c = c.merge(pm, on='pid', how='left')
    cols = BUNDLES['BUN2']
    S = pd.DataFrame(index=c.index)
    for f in ['frag', 'bt', 'btml', 'knn', 'knnx']:
        x = pd.read_parquet(SIG / f'{f}.parquet')
        S = S.join(x[[col for col in x.columns if col in set(cols) | {'fr_pub'} and col not in S]])
    mi = iso_mask(q, c)
    names = list(feats) + ['fr_pub', 'np_likeness'] + list(cols)
    X = np.column_stack([c[feats].values.astype(np.float32), S['fr_pub'].values.astype(np.float32),
                         c.np_likeness.values.astype(np.float32), S[cols].values.astype(np.float32)])
    y = c.is_truth.values.astype(np.int32)
    g = c.qid.values
    Xt, yt, gt = X[mi], y[mi], g[mi]
    panels = q.set_index('qid').panel.reindex(gt).values
    print(f'ISO training rows {mi.sum()} in {len(np.unique(gt))} queries; panels '
          f'{pd.Series(panels).value_counts().to_dict()}; features {len(names)}', flush=True)
    preds = []
    files = {}
    for s in SEEDS:
        m = B.fit_rank(Xt, yt, gt, seed=s, rounds=ROUNDS)
        p = OUT / f'ir2l_seed{s}.txt'
        m.save_model(str(p))
        m2 = lgb.Booster(model_file=str(p))
        a, b = m.predict(X[:5000]), m2.predict(X[:5000])
        assert np.allclose(a, b, atol=1e-9), 'reloaded model differs'
        preds.append(m2.predict(Xt))
        files[p.name] = sha_file(p)
        print(f'seed {s} saved ({time.time() - t0:.0f}s)', flush=True)
    # smoke check (in-sample): share of ISO queries whose truth is first by the averaged score
    sc = np.mean(preds, 0)
    d = pd.DataFrame({'q': gt, 's': sc, 'y': yt})
    d['r'] = d.groupby('q').s.rank(ascending=False, method='first')
    top1 = float((d[d.y == 1].groupby('q').r.min() == 1).mean())
    spec = dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), model='IR2L', seeds=list(SEEDS),
                rounds=ROUNDS, params={k: v for k, v in B.LGB_PARAMS.items()}, lightgbm=lgb.__version__,
                engine_features=list(feats), extra_features=['fr_pub', 'np_likeness'], bundle=list(cols),
                feature_order=names, n_rows=int(mi.sum()), n_queries=int(len(np.unique(gt))),
                panels={k: int(v) for k, v in pd.Series(panels).value_counts().items()},
                insample_top1=top1, files=files,
                layer=dict(lam=2.0, gap=0.05, topn=25, z='ddof=1 within same-formula group, missing -> 0',
                           protect='group lib_max leader kept in its slot when lib_max > 0 and margin >= gap'),
                source='experiments/sigbench_20261202 Enmiendas 16-17 (run_iso_libir.py, run_iso_libir_seeds.py)')
    (OUT / 'feature_spec.json').write_text(json.dumps(spec, indent=1), encoding='utf-8')
    print(f'in-sample top-1 {top1:.4f}; done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
