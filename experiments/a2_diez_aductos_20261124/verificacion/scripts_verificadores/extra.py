"""Extra checks: np_per_adduct_molecules block, and a cause breakdown of the 16 in-library-but-unreachable truths."""
import json
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

OUT = r'C:\Users\Arturo\AppData\Local\Temp\claude\eb800354dc7f5661\bdeb9e28-9b75-4666-9d53-2a188cb062a0\scratchpad\a2_verify'
RUN = r'C:\Kaggle\CASMI 2026\experiments\a2_diez_aductos_20261124\runs\20261124T221306Z_oculto_np'
df = pd.read_pickle(OUT + r'\np_rows.pkl')
mine = pd.read_csv(OUT + r'\my_molecules.csv')
aud = json.load(open(RUN + r'\metrics.json'))['np_per_adduct_molecules']

for conv in ('train', 'hidden'):
    m = mine[mine.conv == conv].set_index('inchikey14')
    n_ok = n_diff = 0; diffs = []
    for a, v in aud.items():
        ks = sorted(set(df.loc[df.adduct == a, 'inchikey14']))
        s = m.loc[ks]
        minev = dict(molecules=len(ks), W10_excluded=int((~s.W10_keep).sum()), VT_excluded=int((~s.VT_keep).sum()),
                     MP_no_prior=int((~s.MP_has_prior).sum()), MP_penalised=int(s.MP_penalised.sum()),
                     MP_rank1_vulnerable=int(s.MP_rank1_vulnerable.sum()), KIT_all_idx0=int(s.KIT_all_idx0.sum()),
                     N1C_no_node=int((~s.N1C_node).sum()), FRAG_GAP_only=int(s.FRAG_GAP_only.sum()),
                     MERGED_inconsistent=int(s.MERGED_inconsistent.sum()), EXT_reachable=int(s.EXT_reachable_AB.sum()),
                     EXT_reachable_A_only=int(s.EXT_reachable.sum()))
        for kk, vv in v.items():
            if minev[kk] == vv:
                n_ok += 1
            else:
                n_diff += 1; diffs.append((a, kk, vv, minev[kk], 'A-only', minev['EXT_reachable_A_only']))
    print(f'np_per_adduct_molecules vs my {conv}-convention flags: {n_ok} equal, {n_diff} different', diffs[:12])

# cause breakdown of EXT in-library-but-unreachable (hidden convention)
ELECTRON = 0.00054858
A = pd.read_parquet(r'C:\Kaggle\CASMI 2026\research\external\extlib_gnps_full\ext_meta.parquet', columns=['inchikey14', 'ionization_mode', 'precursor_mz', 'source_library', 'adduct'])
A = A[~A.source_library.astype(str).str.contains('NIST', case=False)]
A['mode'] = np.where(A.ionization_mode.str.lower().str.contains('pos'), 1, -1)
B = pd.read_parquet(r'C:\Kaggle\CASMI 2026\.cache\r80_polarity\recovery_v1\mounts\casmi-2026-spectral-library-massbankharmonized\spectra.parquet',
                    columns=['inchikey', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset', 'smiles', 'adduct'])
B = B[(~B.is_casmi_subset.astype(bool)) & B.smiles.notna()]
B = B[[int(((np.asarray(a) > 0) & (np.asarray(b) > 0)).sum()) >= 3 for a, b in zip(B.mzs, B.intensities)]].copy()
B['k'] = B.inchikey.str[:14]
B['mode'] = np.where(B.ion_mode.str.lower().str.contains('pos'), 1, -1)
m = mine[mine.conv == 'hidden'].set_index('inchikey14')
causes = {}
for k in m.index[m.EXT_in_lib_but_unreachable]:
    sub = df[df.inchikey14 == k]
    Mt = Descriptors.ExactMolWt(Chem.MolFromSmiles(sub.normalized_smiles.iloc[0]))
    qmodes = set(np.where(sub.ionization_mode == 'positive', 1, -1))
    ra = A[(A.inchikey14 == k) & A['mode'].isin(qmodes)]
    rb = B[(B.k == k) & B['mode'].isin(qmodes)]
    hh_modes = set(np.where(sub.adduct.isin(['[M+H]+']), 1, 0)) | set(np.where(sub.adduct.isin(['[M-H]-']), -1, 0))
    rb_good = rb[np.abs(rb.exact_mass - Mt) <= 0.01]
    if len(ra) == 0 and len(rb) == 0:
        c = 'references only in the other polarity'
    elif len(rb) and len(rb_good) == 0 and any(md in hh_modes for md in rb['mode']):
        c = 'MassBank exact_mass is not the monoisotopic mass (average MW) for every same-mode row'
    elif len(rb_good) and not any(md in hh_modes for md in rb_good['mode']):
        c = 'query adducts are not [M+H]+/[M-H]- (B precursor is synthetic M +- 1.007276)'
    else:
        c = 'same-mode references carry another adduct (A) / no B row'
    causes.setdefault(c, []).append(k)
for c, ks in causes.items():
    print(f'{len(ks):2d}  {c}: {ks}')
