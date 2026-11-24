import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
RDLogger.DisableLog('rdApp.*')
OUT = r'C:\Users\Arturo\AppData\Local\Temp\claude\eb800354dc7f5661\bdeb9e28-9b75-4666-9d53-2a188cb062a0\scratchpad\a2_verify'
df = pd.read_pickle(OUT + r'\np_rows.pkl')
B = pd.read_parquet(r'C:\Kaggle\CASMI 2026\.cache\r80_polarity\recovery_v1\mounts\casmi-2026-spectral-library-massbankharmonized\spectra.parquet',
                    columns=['inchikey', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset', 'smiles'])
B = B[(~B.is_casmi_subset.astype(bool)) & B.smiles.notna()]
B = B[[int(((np.asarray(a) > 0) & (np.asarray(b) > 0)).sum()) >= 3 for a, b in zip(B.mzs, B.intensities)]].copy()
mw = {}
for s in B.smiles.unique():
    m = Chem.MolFromSmiles(s)
    mw[s] = Descriptors.ExactMolWt(m) if m is not None else np.nan
B['rd'] = B.smiles.map(mw)
dev = (B.exact_mass - B.rd).abs()
print('B rows', len(B), 'exact_mass vs RDKit monoisotopic: |dev|>0.01 Da rows', int((dev > 0.01).sum()), 'structures', B.loc[dev > 0.01, 'inchikey'].str[:14].nunique(), 'rdkit-nan', int(B.rd.isna().sum()))
B['k'] = B.inchikey.str[:14]
B['mode'] = np.where(B.ion_mode.str.lower().str.contains('pos'), 1, -1)
for conv in ('train', 'hidden'):
    prec = df.precursor_mz.values - np.where((conv == 'hidden') & (df.ionization_mode.values == 'positive'), 0.00054858, 0.0)
    n_code = n_fix = 0; gained = []
    for k, idx in df.groupby('inchikey14', sort=False).indices.items():
        rb = B[B.k == k]
        if not len(rb):
            continue
        specs = [(1 if df.ionization_mode.values[i] == 'positive' else -1, prec[i]) for i in idx]
        def reach(col):
            for qm, qp in specs:
                tol = qp * 10e-6 + 0.002
                pr = rb[col].values + 1.007276 * rb['mode'].values
                if ((rb['mode'].values == qm) & (pr >= qp - tol) & (pr <= qp + tol)).any():
                    return True
            return False
        a, b = reach('exact_mass'), reach('rd')
        n_code += a; n_fix += b
        if b and not a:
            gained.append(k)
    print(conv, 'reachable_B with exact_mass column (code)', n_code, '| with RDKit monoisotopic mass', n_fix, 'gained', gained)
