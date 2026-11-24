"""Follow-ups: merged-item tie-break variants, ART NH4 differences, VT overlap, unreachable decomposition (scratch only)."""
from collections import Counter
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
Hm, Em, Cm, Nm, Om = 1.00782503207, 0.00054857990, 12.0, 14.0030740048, 15.9949146196
NAm, Km, CLm = 22.9897692809, 38.96370668, 34.96885268
H2O = 2 * Hm + Om
DCHEM = {'[M+H]+': Hm - Em, '[M+NH4]+': Nm + 4 * Hm - Em, '[M+Na]+': NAm - Em, '[M+K]+': Km - Em,
         '[M-H2O+H]+': Hm - H2O - Em, '[M-2H2O+H]+': Hm - 2 * H2O - Em, '[M-H]-': -Hm + Em,
         '[M-H2O-H]-': -Hm - H2O + Em, '[M+CH2O2-H]-': Cm + 2 * Hm + 2 * Om - Hm + Em, '[M+Cl]-': CLm + Em}
TRAINCOUNT = {"[M+H]+": 1324585, "[M-H]-": 465688, "[M+Na]+": 178092, "[M+CH2O2-H]-": 83188, "[M+NH4]+": 53452,
              "[M+Cl]-": 27511, "[M-H2O+H]+": 21682, "[M+K]+": 18955, "[M-2H2O+H]+": 3439, "[M-H2O-H]-": 285}

cols = ['inchikey14', 'normalized_smiles', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
df = pq.read_table(ROOT / 'data/train.parquet', columns=cols + ['ingest_lib'],
                   filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas().reset_index(drop=True)
df['pos'] = df.ionization_mode == 'positive'
mass = {s: Descriptors.ExactMolWt(Chem.MolFromSmiles(s)) for s in df.normalized_smiles.unique()}
df['M'] = df.normalized_smiles.map(mass)

for conv in ('train', 'hidden'):
    d = df.copy()
    d['prec'] = d.precursor_mz.astype(float) - (np.where(d.pos, E_HID, 0.0) if conv == 'hidden' else 0.0)
    first = traincnt = 0
    first16 = traincnt16 = 0
    for key, g in d.groupby('inchikey14', sort=False):
        M = g.M.iloc[0]
        for gsel, tag in ((g, 'all'), (g.iloc[:16], '16')):
            f_inc = t_inc = False
            for pol, gg in gsel.groupby('ionization_mode', sort=False):
                a2 = gg.adduct.tolist(); c = Counter(a2)
                if len(c) < 2:
                    continue
                prec = float(np.median(gg.prec))
                lab_f = max(a2, key=a2.count)
                best = max(c.values())
                lab_t = min((a for a in c if c[a] == best), key=lambda a: (-TRAINCOUNT.get(a, 0), a))
                f_inc |= abs(prec - DCHEM[lab_f] - M) > 0.01
                t_inc |= abs(prec - DCHEM[lab_t] - M) > 0.01
            if tag == 'all':
                first += f_inc; traincnt += t_inc
            else:
                first16 += f_inc; traincnt16 += t_inc
    print(conv, 'MERGED per polarity: first-occurrence', first, '| train-count tie-break (v1engine.merged_adduct)', traincnt,
          '| first 16 spectra: first', first16, 'traincount', traincnt16)

# VT overlap train vs hidden
ind_t = pd.read_csv(OUT / 'indep_train.csv').set_index('inchikey14')
ind_h = pd.read_csv(OUT / 'indep_hidden.csv').set_index('inchikey14')
vt_t = set(ind_t.index[~ind_t.VT]); vt_h = set(ind_h.index[~ind_h.VT])
print('VT excluded train', len(vt_t), 'hidden', len(vt_h), 'both', len(vt_t & vt_h), 'hidden only', len(vt_h - vt_t), 'train only', len(vt_t - vt_h))
ads = df.groupby('inchikey14').adduct.agg(lambda s: '+'.join(sorted(set(s))))
for k in sorted(vt_h):
    e = (ind_h.loc[k, 'T'] - ind_h.loc[k, 'M']) / ind_h.loc[k, 'M'] * 1e6
    print('  VT-excluded hidden', k, ads[k], 'n', int(ind_h.loc[k, 'n']), 'err_ppm(T-M)/M', round(e, 2), 'in train-excl' if k in vt_t else '')
pen_t = set(ind_t.index[ind_t.MP_pen]); pen_h = set(ind_h.index[ind_h.MP_pen])
print('MP penalised train', len(pen_t), 'hidden', len(pen_h), 'both', len(pen_t & pen_h))

# unreachable decomposition with the Source A adduct column
X = pd.read_csv(OUT / 'ext_hidden.csv').set_index('key')
ext = pd.read_parquet(ROOT / 'research/external/extlib_gnps_full/ext_meta.parquet')
ext = ext[~ext.source_library.astype(str).str.contains('NIST', case=False)]
ext['mode'] = np.where(ext.ionization_mode.astype(str).str.lower().str.contains('pos'), 1, -1)
mb = pd.read_parquet(ROOT / '.cache/r80_polarity/recovery_v1/mounts/casmi-2026-spectral-library-massbankharmonized/spectra.parquet',
                     columns=['smiles', 'inchikey', 'exact_mass', 'ion_mode', 'is_casmi_subset', 'mzs', 'intensities'])
mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna()].copy()
npk = np.array([int(((np.asarray(a, float) > 0) & (np.asarray(b, float) > 0)).sum()) for a, b in zip(mb.mzs, mb.intensities)])
mb = mb[npk >= 3]
mb['k14'] = mb.inchikey.astype(str).str[:14]
mb['mode'] = np.where(mb.ion_mode.astype(str).str.lower().str.contains('pos'), 1, -1)
unr = X.index[X.unreach]
for k in unr:
    g = df[df.inchikey14 == k]
    M = g.M.iloc[0]
    a_rows = ext[ext.inchikey14 == k]
    b_rows = mb[mb.k14 == k]
    print(k, 'query adducts', sorted(set(g.adduct)), '| A:', sorted(set(zip(a_rows['mode'], a_rows.adduct.astype(str))))[:6],
          '| B modes:', sorted(set(b_rows['mode'])), 'B exact_mass - M (mDa):',
          sorted(set(np.round((b_rows.exact_mass.astype(float) - M) * 1000, 1)))[:4])
