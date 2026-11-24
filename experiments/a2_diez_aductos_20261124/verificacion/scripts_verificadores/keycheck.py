import numpy as np, pandas as pd, pyarrow.parquet as pq
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
ROOT = Path(r'C:\Kaggle\CASMI 2026')
E_HID = 0.00054858
df = pq.read_table(ROOT / 'data/train.parquet', columns=['inchikey14','normalized_smiles','adduct','ionization_mode','precursor_mz','ingest_lib'],
                   filters=[('ingest_lib','=','enveda-np-examples')]).to_pandas()
df['pos'] = df.ionization_mode == 'positive'
df['prec'] = df.precursor_mz.astype(float) - np.where(df.pos, E_HID, 0.0)
taut = rdMolStandardize.TautomerEnumerator()
def keys(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if m is None: return None, None
    return Chem.MolToInchiKey(m)[:14], Chem.MolToInchiKey(taut.Canonicalize(m))[:14]
truth_metric = {k: keys(s)[1] for k, s in df.groupby('inchikey14').normalized_smiles.first().items()}
ext = pd.read_parquet(ROOT / 'research/external/extlib_gnps_full/ext_meta.parquet')
ext = ext[~ext.source_library.astype(str).str.contains('NIST', case=False)].copy()
ext['mode'] = np.where(ext.ionization_mode.astype(str).str.lower().str.contains('pos'), 1, -1)
mb = pd.read_parquet(ROOT / '.cache/r80_polarity/recovery_v1/mounts/casmi-2026-spectral-library-massbankharmonized/spectra.parquet',
                     columns=['smiles','inchikey','exact_mass','ion_mode','is_casmi_subset','mzs','intensities'])
mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna()].copy()
npk = np.array([int(((np.asarray(a, float) > 0) & (np.asarray(b, float) > 0)).sum()) for a, b in zip(mb.mzs, mb.intensities)])
mb = mb[npk >= 3].drop(columns=['mzs','intensities'])
mb['mode'] = np.where(mb.ion_mode.astype(str).str.lower().str.contains('pos'), 1, -1)
mb['prec'] = mb.exact_mass.astype(float) + 1.007276 * mb['mode']
mb['k14'] = mb.inchikey.astype(str).str[:14]
res = {}
for src, R, pc, kc, sc in (('A', ext, 'precursor_mz', 'inchikey14', 'normalized_smiles'), ('B', mb, 'prec', 'k14', 'smiles')):
    reach_col, reach_std, reach_metric = set(), set(), set()
    nwin = 0; nmis = 0
    for mode in (1, -1):
        d = R[R['mode'] == mode].sort_values(pc, kind='stable')
        P = d[pc].to_numpy(float); K = d[kc].astype(str).to_numpy(); S = d[sc].to_numpy()
        cache = {}
        for key, g in df.groupby('inchikey14', sort=False):
            for _, s in g[g.pos == (mode == 1)].iterrows():
                tol = s.prec * 10e-6 + 0.002
                lo, hi = np.searchsorted(P, s.prec - tol, 'left'), np.searchsorted(P, s.prec + tol, 'right')
                for i in range(lo, hi):
                    if S[i] not in cache: cache[S[i]] = keys(S[i])
                    std, met = cache[S[i]]
                    nwin += 1; nmis += (std is not None and std != K[i])
                    if K[i] == key: reach_col.add(key)
                    if std == key: reach_std.add(key)
                    if met is not None and met == truth_metric[key]: reach_metric.add(key)
    res[src] = dict(window_rows=nwin, column_key_ne_smiles_key=nmis, reach_by_column=len(reach_col), reach_by_smiles_std_key=len(reach_std),
                    reach_by_metric_key=len(reach_metric))
print(res)
