"""Read-only. (1) low-information spectra per molecule (np-examples vs enveda-180 vs visible test)
(2) is the visible test electron-corrected? match visible-test spectra to identical train spectra and compare precursor m/z."""
import sys, json
import numpy as np, pandas as pd, pyarrow.parquet as pq
ROOT, OUT = sys.argv[1], sys.argv[2]
res = {}
cols = ['ingest_lib', 'inchikey14', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'num_peaks']
npx = pq.read_table(f'{ROOT}/data/train.parquet', columns=cols, filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
def info(mz, it, prec):
    mz = np.asarray(mz); it = np.asarray(it)
    if not len(mz) or it.max() <= 0:
        return 0, 1.0
    it = it / it.max()
    frag = (mz < prec - 1.5) & (it >= 0.05)
    pshare = float(it[np.abs(mz - prec) <= 0.01].sum() / it.sum())
    return int(frag.sum()), pshare
def lowinfo_stats(df, key):
    f = [info(m, i, p) for m, i, p in zip(df.ms2_mzs, df.ms2_normalized_intensities, df.precursor_mz)]
    df = df.assign(nfrag=[x[0] for x in f], pshare=[x[1] for x in f])
    df['low'] = (df.nfrag <= 2) | (df.pshare >= 0.5)
    per = df.groupby(key).agg(n=('low', 'size'), nlow=('low', 'sum'))
    out = dict(spectra=len(df), low_spectra_share=round(float(df.low.mean()), 3),
               low_share_by_adduct={a: round(float(g.low.mean()), 3) for a, g in df.groupby('adduct') if len(g) >= 5},
               molecules=len(per), mol_with_low=int((per.nlow > 0).sum()), mol_with_low_and_informative=int(((per.nlow > 0) & (per.nlow < per.n)).sum()),
               mol_all_low=int((per.nlow == per.n).sum()))
    return out
res['np_examples'] = lowinfo_stats(npx, 'inchikey14')
te = pd.read_parquet(f'{ROOT}/data/test.parquet', columns=['molecule_id', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
res['test_visible'] = lowinfo_stats(te, 'molecule_id')
# (2) electron-correction status of the visible test: exact spectral matches in enveda-180
e180 = pq.read_table(f'{ROOT}/data/train.parquet', columns=['ingest_lib', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'num_peaks'],
                     filters=[('ingest_lib', '=', 'enveda-180')]).to_pandas()
e180['sig'] = [f'{len(m)}|{m[0]:.4f}|{m[-1]:.4f}' if len(m) else '' for m in e180.ms2_mzs]
te['sig'] = [f'{len(m)}|{m[0]:.4f}|{m[-1]:.4f}' if len(m) else '' for m in te.ms2_mzs]
idx = e180.drop_duplicates('sig').set_index('sig')
m = te.join(idx[['precursor_mz', 'adduct']], on='sig', rsuffix='_tr')
m = m[m.precursor_mz_tr.notna() & (m.adduct == m.adduct_tr)]
m['d_mDa'] = (m.precursor_mz - m.precursor_mz_tr) * 1000
res['visible_vs_train_precursor'] = {pol: dict(n=int(len(g)), median_mDa=round(float(g.d_mDa.median()), 4), p5=round(float(g.d_mDa.quantile(.05)), 4),
                                               p95=round(float(g.d_mDa.quantile(.95)), 4))
                                     for pol, g in m.groupby('ionization_mode')}
res['visible_matched'] = int(len(m)); res['visible_total'] = int(len(te))
json.dump(res, open(OUT, 'w'), indent=1, default=str)
print('done')
