"""Consistency check of the deployable K01 module against the bench implementation (sigbench_20261202).

For a sample of S2 ISO queries, runs kaggle_k01/k01_layer.Library.kn on the bench candidates with the bench query
spectra converted to the competition test format. The deployable variant excludes self (InChIKey14) and every
same-mass library structure before taking the top 10; the bench "xiso" variant drops same-mass neighbours after
taking the top 10 (no backfill). Both must agree exactly on candidates whose bench top-10 had no same-mass
neighbour; elsewhere they may differ. Prints agreement statistics.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP)); sys.path.insert(0, str(HERE))
os.environ.setdefault('V3CODE', str(EXP / 'data' / 'code'))
import bench as B  # noqa: E402
from run_wave1 import iso_mask  # noqa: E402
import k01_layer as K  # noqa: E402


def main(n_q=24, seed=0):
    t = time.time()
    q, c, feats = B.load()
    mi = iso_mask(q, c)
    ci = c.loc[mi]
    rng = np.random.default_rng(seed)
    qs = rng.choice(sorted(ci.qid.unique()), n_q, replace=False)
    D = pd.read_parquet(EXP / 'data' / 'signals' / 'knn_detail.parquet')
    ts = pd.read_parquet(EXP / 'data' / 'aux' / 'train_structs.parquet', columns=['sid', 'mass'])
    tgt = q.set_index('qid').target
    D['iso'] = np.abs(ts.set_index('sid').mass.reindex(D.sid.values).values - tgt.reindex(D.qid.values).values) < K.ISO_DA
    D = D[D.qid.isin(qs)]
    lib = K.Library(EXP / 'data' / 'work', fp_cache=EXP / 'data' / 'signals' / 'k01_libfp.npz',
                    structs=EXP / 'data' / 'aux' / 'train_structs.parquet')
    sp = pd.read_parquet(EXP / 'data' / 'bench' / 'spectra.parquet')
    rows = []
    for qd in qs:
        g = sp[sp.qid == qd]
        tf = pd.DataFrame({'ms2_mzs': g.mz.values, 'ms2_normalized_intensities': g.it.values,
                           'ionization_mode': np.where(g['mode'].values == 1, 'positive', 'negative'),
                           'precursor_mz': g.prec.values, 'adduct': g.adduct.values})
        qspec = K.query_spectra(tf)
        M = float(tgt[qd])
        cc = ci[ci.qid == qd]
        kn = lib.kn(cc.smiles.tolist(), M, qspec)
        d = D[D.qid == qd]
        for pid, v in zip(cc.pid.values, kn):
            dd = d[d.pid == pid]
            keep = dd[~dd.iso]
            w = keep.tan.values ** 4
            ref = float((w * keep.s.values).sum() / w.sum()) if len(keep) else np.nan
            rows.append(dict(qid=qd, pid=pid, dep=v, bench_xiso=ref, clean=not dd.iso.any() and len(dd) == 10))
    R = pd.DataFrame(rows)
    cl = R[R.clean & R.dep.notna() & R.bench_xiso.notna()]
    print(f'{len(R)} candidates, {len(cl)} clean; max |dep - bench| on clean rows: '
          f'{np.abs(cl.dep - cl.bench_xiso).max():.2e}; all rows Spearman '
          f'{R[["dep", "bench_xiso"]].corr(method="spearman").iloc[0, 1]:.4f} ({time.time() - t:.0f}s)')
    R.to_csv(EXP / 'results' / 'knn_robust' / 'validate_layer.csv', index=False)


if __name__ == '__main__':
    main()
