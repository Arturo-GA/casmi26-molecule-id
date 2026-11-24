import numpy as np, pandas as pd, pyarrow.parquet as pq
from pathlib import Path
ROOT = Path(r'C:\Kaggle\CASMI 2026')
E_HID = 0.00054858
cols = ['inchikey14', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
df = pq.read_table(ROOT / 'data/train.parquet', columns=cols + ['ingest_lib'], filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas().reset_index(drop=True)
df['pos'] = df.ionization_mode == 'positive'
df['prec'] = df.precursor_mz.astype(float) - np.where(df.pos, E_HID, 0.0)
lm = 17.026549
for key, g in df.groupby('inchikey14', sort=False):
    pos16 = set(g.index[:16])
    for idx, s in g[g.adduct == '[M+NH4]+'].iterrows():
        mz = np.asarray(s.ms2_mzs, float); it = np.asarray(s.ms2_normalized_intensities, float)
        tol = max(0.005, s.prec * 10e-6)
        hit = (np.abs((s.prec - mz) - lm) <= tol) & (it > 0)
        if hit.any():
            below = it <= s.prec + 2.0
            mx = it[mz <= s.prec + 2.0].max()
            rel = it[hit] / mx
            # rank of the hit peak among peaks >= 0.001*mx (clean) and its rank by intensity
            keep = (mz <= s.prec + 2.0) & (mz > 0) & (it >= 0.001 * mx)
            order = np.sort(it[keep])[::-1]
            rank = [int((order > v).sum()) + 1 for v in it[hit]]
            print(key, 'spec', idx, 'in_first16', idx in pos16, 'npeaks', len(mz), 'rel_int', np.round(rel, 5).tolist(), 'int_rank', rank)
