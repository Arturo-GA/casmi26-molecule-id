"""How much of the soft/hard counts is attributable to adduct handling (the protocol's question), not to the centre/tolerance."""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

OUT = r'C:\Users\Arturo\AppData\Local\Temp\claude\eb800354dc7f5661\bdeb9e28-9b75-4666-9d53-2a188cb062a0\scratchpad\a2_verify'
df = pd.read_pickle(OUT + r'\np_rows.pkl')
df['pos'] = df.ionization_mode.values == 'positive'
mine = pd.read_csv(OUT + r'\my_molecules.csv')
ELECTRON = 0.00054858
D = {'[M+H]+': 1.00727645, '[M+NH4]+': 18.03382555, '[M+Na]+': 22.98922070, '[M+K]+': 38.96315810,
     '[M-H2O+H]+': -17.00328823, '[M-2H2O+H]+': -35.01385292, '[M-H]-': -1.00727645, '[M-H2O-H]-': -19.01784114,
     '[M+CH2O2-H]-': 44.99820285, '[M+Cl]-': 34.96940126}
D23 = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
       '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}
M = {k: Descriptors.ExactMolWt(Chem.MolFromSmiles(g.normalized_smiles.iloc[0])) for k, g in df.groupby('inchikey14', sort=False)}

for conv in ('train', 'hidden'):
    prec = df.precursor_mz.values - np.where((conv == 'hidden') & df.pos.values, ELECTRON, 0.0)
    pen_c23 = set(); pen_all = set(); r1_c23 = set(); r1_all = set(); pen_hh = set(); n_hh = 0
    for k, idx in df.groupby('inchikey14', sort=False).indices.items():
        ads = df.adduct.values[idx]; p = prec[idx]
        nm23 = np.array([pp - D23[a] for pp, a in zip(p, ads) if a in D23])
        nmall = np.array([pp - D[a] for pp, a in zip(p, ads)])
        for nm, ps, rs in ((nm23, pen_c23, r1_c23), (nmall, pen_all, r1_all)):
            nm = nm[nm > 50]
            if not len(nm):
                continue
            ppm = (M[k] - np.median(nm)) / np.median(nm) * 1e6
            if abs(ppm + 1.5) > 3:
                ps.add(k)
            if abs(ppm + 1.5) > 5:
                rs.add(k)
        # only [M+H]+/[M-H]- spectra (the adducts the -1.5 ppm band can be attributed to directly)
        hh = np.array([pp - D23[a] for pp, a in zip(p, ads) if a in ('[M+H]+', '[M-H]-')])
        if len(hh):
            n_hh += 1
            ppm = (M[k] - np.median(hh)) / np.median(hh) * 1e6
            if abs(ppm + 1.5) > 3:
                pen_hh.add(k)
    print(f'{conv}: MP penalised cell-23 table {len(pen_c23)}, with water-loss spectra kept {len(pen_all)}, '
          f'status changed by dropping water losses {len(pen_c23 ^ pen_all)} {sorted(pen_c23 ^ pen_all)}; '
          f'rank1 {len(r1_c23)} vs {len(r1_all)}; penalised using only [M+H]+/[M-H]- spectra {len(pen_hh)} of {n_hh}')
    m = mine[mine.conv == conv].set_index('inchikey14')
    pk = m.index[m.MP_penalised]
    only_hh = [k for k in pk if set(df.loc[df.inchikey14 == k, 'adduct']) <= {'[M+H]+', '[M-H]-'}]
    print(f'   penalised molecules whose spectra are ONLY [M+H]+/[M-H]-: {len(only_hh)} of {len(pk)}')
    vt = m.index[~m.VT_keep]
    print(f'   VT-excluded molecules with any [M+K]+ spectrum: {sum("[M+K]+" in set(df.loc[df.inchikey14 == k, "adduct"]) for k in vt)}; '
          f'with only [M+H]+/[M-H]- spectra: {sum(set(df.loc[df.inchikey14 == k, "adduct"]) <= {"[M+H]+", "[M-H]-"} for k in vt)} of {len(vt)}')
    # [M+K]+ molecules at molecule level
    kmols = sorted(set(df.loc[df.adduct == '[M+K]+', 'inchikey14']))
    print(f'   [M+K]+ molecules {len(kmols)}: VT-excluded {int((~m.loc[kmols, "VT_keep"]).sum())}, W10-excluded {int((~m.loc[kmols, "W10_keep"]).sum())}, '
          f'only-[M+K]+ molecules {sum(set(df.loc[df.inchikey14 == k, "adduct"]) == {"[M+K]+"} for k in kmols)}')
    # EXT: the 16 in-library but unreachable
    un = m.index[m.EXT_in_lib_but_unreachable]
    print(f'   EXT in library but unreachable: {len(un)}')

# detail of EXT unreachable (hidden convention), with the reason
A = pd.read_parquet(r'C:\Kaggle\CASMI 2026\research\external\extlib_gnps_full\ext_meta.parquet', columns=['inchikey14', 'ionization_mode', 'precursor_mz', 'source_library', 'adduct'])
A = A[~A.source_library.astype(str).str.contains('NIST', case=False)]
B = pd.read_parquet(r'C:\Kaggle\CASMI 2026\.cache\r80_polarity\recovery_v1\mounts\casmi-2026-spectral-library-massbankharmonized\spectra.parquet',
                    columns=['inchikey', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset', 'smiles', 'adduct'])
B = B[(~B.is_casmi_subset.astype(bool)) & B.smiles.notna()]
B = B[[int(((np.asarray(a) > 0) & (np.asarray(b) > 0)).sum()) >= 3 for a, b in zip(B.mzs, B.intensities)]]
B['k'] = B.inchikey.str[:14]
m = mine[mine.conv == 'hidden'].set_index('inchikey14')
prec = df.precursor_mz.values - np.where(df.pos.values, ELECTRON, 0.0)
df['prec_h'] = prec
cls = {}
for k in m.index[m.EXT_in_lib_but_unreachable]:
    sub = df[df.inchikey14 == k]
    qa = sorted(set(zip(sub.ionization_mode.str[:3], sub.adduct)))
    ra = A[A.inchikey14 == k]; rb = B[B.k == k]
    sa = sorted(set(zip(ra.ionization_mode.str[:3], ra.adduct)))
    sb = sorted(set(zip(rb.ion_mode.str.lower().str[:3], rb.adduct.fillna('NA'))))
    qmodes = set(sub.ionization_mode.str[:3])
    rmodes = set(ra.ionization_mode.str[:3]) | set(rb.ion_mode.str.lower().str[:3])
    hh = any(a in ('[M+H]+', '[M-H]-') for a in sub.adduct)
    reason = 'mode mismatch only' if not (qmodes & rmodes) else ('no [M+H]+/[M-H]- query' if not hh else 'same mode, precursor outside window')
    cls[reason] = cls.get(reason, 0) + 1
    print(k, 'queries', qa, '| A refs', sa[:6], '| B refs', sb[:6], '->', reason)
print('EXT unreachable reasons (hidden):', cls)
