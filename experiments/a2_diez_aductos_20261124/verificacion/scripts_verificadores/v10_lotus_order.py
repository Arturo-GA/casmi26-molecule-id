import numpy as np, pandas as pd, pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
RDLogger.DisableLog('rdApp.*')
ROOT = 'C:/Kaggle/CASMI 2026'
E = 0.00054858
H, e, C, N, O = 1.00782503207, 0.00054857990, 12.0, 14.0030740048, 15.9949146196
NA, K, CL = 22.9897692809, 38.96370668, 34.96885268
P, H2O = H - e, 2 * H + O
D = {'[M+H]+': P, '[M+NH4]+': N + 4 * H - e, '[M+Na]+': NA - e, '[M+K]+': K - e, '[M-H2O+H]+': P - H2O, '[M-2H2O+H]+': P - 2 * H2O,
     '[M-H]-': -P, '[M-H2O-H]-': -P - H2O, '[M+CH2O2-H]-': C + 2 * H + 2 * O - P, '[M+Cl]-': CL + e}
df = pq.read_table(ROOT + '/data/train.parquet', columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'ionization_mode', 'precursor_mz'],
                   filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
Ms = {s: Descriptors.ExactMolWt(Chem.MolFromSmiles(s)) for s in df.normalized_smiles.unique()}
df['M'] = df.normalized_smiles.map(Ms)
for conv in ('train', 'hidden'):
    d = df.copy()
    d['prec'] = d.precursor_mz.astype(float) - (np.where(d.ionization_mode.eq('positive'), E, 0.0) if conv == 'hidden' else 0.0)
    d['nm'] = d.prec - d.adduct.map(D)
    d['ppm'] = (d.nm - d.M) / d.M * 1e6
    out = d[d.ppm.abs() > 15]
    print(conv, 'spectra outside +-15 ppm (LOTUS uses the FIRST spectrum only):')
    for k, r in out.iterrows():
        g = d[d.inchikey14 == r.inchikey14]
        first = g.index[0] == k
        print(f'   {r.inchikey14} {r.adduct} {r.ppm:.2f} ppm; molecule has {len(g)} spectra ({"+".join(sorted(set(g.adduct)))}); is first in file order: {first}')
    print('  expected LOTUS exclusions under random row order:', round(sum(1 / len(d[d.inchikey14 == r.inchikey14]) for _, r in out.iterrows()), 3))
