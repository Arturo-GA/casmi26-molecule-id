"""Classify the 16 in-library-but-unreachable molecules; find the ART NH4 differences; per-adduct EXT A vs A|B (scratch)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog('rdApp.*')
ROOT = Path(r'C:\Kaggle\CASMI 2026')
OUT = Path(__file__).parent
RUN = ROOT / 'experiments/a2_diez_aductos_20261124/runs/20261124T221306Z_oculto_np'
E_HID = 0.00054858
cols = ['inchikey14', 'normalized_smiles', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
df = pq.read_table(ROOT / 'data/train.parquet', columns=cols + ['ingest_lib'],
                   filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas().reset_index(drop=True)
df['pos'] = df.ionization_mode == 'positive'
df['prec'] = df.precursor_mz.astype(float) - np.where(df.pos, E_HID, 0.0)
mass = {s: Descriptors.ExactMolWt(Chem.MolFromSmiles(s)) for s in df.normalized_smiles.unique()}
df['M'] = df.normalized_smiles.map(mass)

X = pd.read_csv(OUT / 'ext_hidden.csv').set_index('key')
ext = pd.read_parquet(ROOT / 'research/external/extlib_gnps_full/ext_meta.parquet')
ext = ext[~ext.source_library.astype(str).str.contains('NIST', case=False)].copy()
ext['mode'] = np.where(ext.ionization_mode.astype(str).str.lower().str.contains('pos'), 1, -1)
mb = pd.read_parquet(ROOT / '.cache/r80_polarity/recovery_v1/mounts/casmi-2026-spectral-library-massbankharmonized/spectra.parquet',
                     columns=['smiles', 'inchikey', 'exact_mass', 'ion_mode', 'is_casmi_subset', 'mzs', 'intensities'])
mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna()].copy()
npk = np.array([int(((np.asarray(a, float) > 0) & (np.asarray(b, float) > 0)).sum()) for a, b in zip(mb.mzs, mb.intensities)])
mb = mb[npk >= 3].drop(columns=['mzs', 'intensities'])
mb['k14'] = mb.inchikey.astype(str).str[:14]
mb['mode'] = np.where(mb.ion_mode.astype(str).str.lower().str.contains('pos'), 1, -1)

cls = {}
for k in X.index[X.unreach]:
    g = df[df.inchikey14 == k]
    M = g.M.iloc[0]
    modes = set(np.where(g.pos, 1, -1))
    A = ext[(ext.inchikey14 == k)]
    B = mb[(mb.k14 == k)]
    A_same = A[A['mode'].isin(modes)]
    B_same = B[B['mode'].isin(modes)]
    B_same_ok = B_same[np.abs(B_same.exact_mass.astype(float) - M) <= 0.003]
    reasons = []
    if A_same.empty and B_same.empty:
        reasons.append('polarity: library entries only in the other ion mode')
    if not A_same.empty:
        reasons.append('A same mode, but its references are other adducts (m/z vs m/z): ' + ','.join(sorted(set(A_same.adduct.astype(str)))))
    if not B_same.empty and B_same_ok.empty:
        reasons.append('B same mode, but MassBank exact_mass differs from M by ' +
                       ','.join(f'{x:.1f}' for x in sorted(set((B_same.exact_mass.astype(float) - M) * 1000))) + ' mDa')
    if not B_same_ok.empty:
        hasH = any((a == '[M+H]+' and 1 in set(B_same_ok['mode'])) or (a == '[M-H]-' and -1 in set(B_same_ok['mode'])) for a in g.adduct)
        reasons.append('B same mode with correct mass; query has [M+-H] in that mode: ' + str(hasH) + ' (adducts ' + ','.join(sorted(set(g.adduct))) + ')')
    cls[k] = reasons
for k, r in cls.items():
    print(k, '|', ' || '.join(r))

# adduct-caused = some same-mode entry with the right mass exists but the query adducts cannot hit its m/z
adduct_caused = [k for k, r in cls.items() if any(x.startswith('A same mode') or (x.startswith('B same mode with correct mass') and x.endswith(')') and 'False' in x) for x in r)]
polarity_only = [k for k, r in cls.items() if all(x.startswith('polarity') for x in r)]
mass_only = [k for k, r in cls.items() if all(x.startswith('B same mode, but MassBank') for x in r)]
print('adduct-related', len(adduct_caused), 'polarity only', len(polarity_only), 'MassBank-mass only', len(mass_only), 'total', len(cls))

# per-adduct carriers: EXT_reachable (run.py field = Source A only) vs A|B
pa = {}
carry = df.groupby('inchikey14').adduct.agg(set)
for a in ['[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+NH4]+', '[M+Na]+', '[M-H2O+H]+', '[M+K]+', '[M-2H2O+H]+', '[M+Cl]-', '[M-H2O-H]-']:
    ks = carry.index[carry.map(lambda s: a in s)]
    pa[a] = (int(X.loc[ks, 'reachA'].sum()), int(X.loc[ks, 'reach'].sum()), len(ks))
print('per adduct (reachA, reachA|B, n):', pa)
