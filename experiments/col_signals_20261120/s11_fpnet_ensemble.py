"""S11: does a different model family (my 0.01-Da binned MLP trained on every library, S9) add to the REAL public
fold-safe FPNet on the natural-product panel?  Same identified pool candidates as S10; scores joined from the
S9 pairs (candidates within +-10 ppm of the true mass).  Descriptive, n ~ 220.  Output: results/s11.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE / 'results'
EXT = HERE.parents[1] / 'research' / 'external' / 'fold_safe_fpnet_meta'
LAMS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
EXTRA = [c for c in sys.argv[1:]] or ['SPEC_HRALL', 'SPEC_KIT', 'SPEC_A1b']

sm = pd.read_parquet(R / 'struct_meta.parquet', columns=['inchikey14', 'in_np_examples'])
pm = pd.read_parquet(R / 'pool_meta.parquet', columns=['key'])
ukey = np.concatenate([sm.inchikey14.values, pm.key.values])
pairs = pd.read_parquet(R / ('s3_pairs_' + __import__('os').environ.get('S11_TAG', 's9') + '.parquet'), columns=['q', 'c'] + EXTRA)
pairs = pairs[sm.in_np_examples.values[pairs.q.values]]
pairs['molecule'] = sm.inchikey14.values[pairs.q.values]
pairs['scorer_key'] = ukey[pairs.c.values]
ids = pd.read_parquet(EXT / 'panel_metric_identities.parquet')
sc = pd.read_parquet(EXT / 'panel_fpnet_scores.parquet')
d = ids.merge(sc, on=['molecule', 'candidate_row', 'tier_row'], how='left').dropna(subset=['fold0_full'])
e = d.groupby(['molecule', 'scorer_key'], as_index=False)['fold0_full'].max()
e = e.merge(pairs.drop_duplicates(['molecule', 'scorer_key'])[['molecule', 'scorer_key'] + EXTRA], on=['molecule', 'scorer_key'], how='inner')
e['is_true'] = e.scorer_key == e.molecule
ok = e.groupby('molecule').agg(t=('is_true', 'sum'), n=('is_true', 'size'))
e = e[e.molecule.isin(ok.index[(ok.t == 1) & (ok.n >= 2)])].reset_index(drop=True)
mols = np.sort(e.molecule.unique())
print('molecules', len(mols), 'mean candidates', round(len(e) / len(mols), 1))
z = lambda col: e.groupby('molecule')[col].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9)).values  # noqa: E731
zf = z('fold0_full')


def rr_of(s):
    t = pd.Series(np.where(e.is_true.values, s, np.nan)).groupby(e.molecule.values).transform('max').values
    rank = pd.Series((s > t + 1e-12).astype(float)).groupby(e.molecule.values).sum() + 1
    return np.where(rank.values <= 25, 1.0 / rank.values, 0.0)


out = {}
rng = np.random.default_rng(0)
base = rr_of(zf)
print(f'FPNet fold0 alone: MRR {base.mean():.4f} top1 {(base == 1).mean():.3f}')
for col in EXTRA:
    zx = z(col)
    alone = rr_of(zx)
    rr = {lam: rr_of(zf + lam * zx) for lam in LAMS}
    cv = []
    for rep in range(20):
        perm = np.random.default_rng(100 + rep).permutation(len(mols))
        dl = np.zeros(len(mols))
        for f in range(5):
            te = perm[f::5]
            trn = np.setdiff1d(perm, te)
            best = max(LAMS, key=lambda L: rr[L][trn].mean())
            dl[te] = rr[best][te] - base[te]
        cv.append(dl)
    cvm = np.mean(cv, axis=0)
    boot = [cvm[rng.integers(0, len(cvm), len(cvm))].mean() for _ in range(2000)]
    bl = max(LAMS, key=lambda L: rr[L].mean())
    dlt = rr[bl] - base
    out[col] = {'alone_mrr': float(alone.mean()), 'alone_top1': float((alone == 1).mean()),
                'by_lambda': {str(l): float(rr[l].mean()) for l in LAMS},
                'crossfit_d': float(cvm.mean()), 'crossfit_ci': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                'best_lambda': bl, 'best_top1': float((rr[bl] == 1).mean()), 'up_down_best': [int((dlt > 1e-9).sum()), int((dlt < -1e-9).sum())]}
    print(f"{col:11s} alone MRR {alone.mean():.4f} top1 {(alone == 1).mean():.3f} | FPNet+lam*x:",
          ' '.join(f"{l}:{rr[l].mean():.4f}" for l in LAMS))
    print(f"            crossfit d {cvm.mean():+.4f} [{np.percentile(boot, 2.5):+.4f},{np.percentile(boot, 97.5):+.4f}]",
          'best lam', bl, 'top1', round(float((rr[bl] == 1).mean()), 3), 'up/down', out[col]['up_down_best'])
(R / ('s11_' + __import__('os').environ.get('S11_TAG', 's9') + '.json')).write_text(json.dumps(out, indent=1), encoding='utf-8')
