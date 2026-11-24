"""Per-molecule check of the 16 'in library but unreachable' NP truths (read-only; scratch output only)."""
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
RDLogger.DisableLog('rdApp.*')

ROOT = 'C:/Kaggle/CASMI 2026'
R = ROOT + '/experiments/a2_diez_aductos_20261124/runs/20261124T221306Z_oculto_np'
OUT = 'C:/Users/Arturo/AppData/Local/Temp/claude/eb800354dc7f5661/bdeb9e28-9b75-4666-9d53-2a188cb062a0/scratchpad/a2_verify'
E = 0.00054858
EXT_PPM, EXT_DA = 10e-6, 0.002
D = {'[M+H]+': 1.007276, '[M+NH4]+': 18.033823, '[M-H2O+H]+': 1.007276 - 18.010565, '[M-2H2O+H]+': 1.007276 - 36.02113,
     '[M+Na]+': 22.989218, '[M+K]+': 38.963158, '[M-H]-': -1.007276, '[M-H2O-H]-': -1.007276 - 18.010565,
     '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}

mol = pd.read_csv(R + '/molecules.csv')
h = mol[mol.conv == 'hidden'].set_index('inchikey14')
unreach = h[(h.EXT_struct_in_A | h.EXTB_struct_in_B) & ~h.EXT_reachable_AB]
keys16 = list(unreach.index)
print('unreachable count', len(keys16))

np_ = pq.read_table(ROOT + '/data/train.parquet', columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'ionization_mode',
                                                          'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'],
                    filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
np_['pos'] = np_.ionization_mode.eq('positive')
np_['mode'] = np.where(np_.pos, 1, -1)
np_['prec_h'] = np_.precursor_mz.astype(float) - np.where(np_.pos, E, 0.0)

ext = pd.read_parquet(ROOT + '/research/external/extlib_gnps_full/ext_meta.parquet',
                      columns=['inchikey14', 'normalized_smiles', 'adduct', 'ionization_mode', 'precursor_mz', 'source_library'])
ext = ext[~ext.source_library.astype(str).str.contains('NIST', case=False)].copy()
ext['mode'] = np.where(ext.ionization_mode.astype(str).str.lower().str.contains('pos'), 1, -1)
mb = pd.read_parquet(ROOT + '/.cache/r80_polarity/recovery_v1/mounts/casmi-2026-spectral-library-massbankharmonized/spectra.parquet',
                     columns=['smiles', 'inchikey', 'exact_mass', 'precursor_mz', 'adduct', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset'])
mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna() & mb.exact_mass.notna()].copy()
npk = np.array([int(((np.asarray(a, float) > 0) & (np.asarray(b, float) > 0)).sum()) for a, b in zip(mb.mzs, mb.intensities)])
mb = mb[npk >= 3].copy()
mb['mode'] = np.where(mb.ion_mode.astype(str).str.lower().str.contains('pos'), 1, -1)
mb['k14'] = mb.inchikey.astype(str).str[:14]
mb['prec_syn'] = mb.exact_mass.astype(float) + 1.007276 * mb['mode']


def cosine(qm, qi, rm, ri, tol=0.015):
    """cell_29 calc_cosine (sqrt intensities, greedy one-to-one), re-implemented."""
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa, ra = np.sqrt(qi), np.sqrt(ri)
    qa = qa / (np.linalg.norm(qa) + 1e-12)
    ra = ra / (np.linalg.norm(ra) + 1e-12)
    j0 = np.searchsorted(rm, qm - tol, 'left')
    j1 = np.searchsorted(rm, qm + tol, 'right')
    pairs = [(qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])]
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); s += p; n += 1
    return float(s), n


rows = []
for k in keys16:
    g = np_[np_.inchikey14 == k]
    M = Descriptors.ExactMolWt(Chem.MolFromSmiles(g.normalized_smiles.iloc[0]))
    q_modes = set(g['mode'])
    q_desc = '; '.join(f"{a}({'+' if m == 1 else '-'})" for a, m in zip(g.adduct, g['mode']))
    a_rows = ext[ext.inchikey14 == k]
    b_rows = mb[mb.k14 == k]
    a_modes = set(a_rows['mode']); b_modes = set(b_rows['mode'])
    lib_modes = a_modes | b_modes
    same_mode = bool(q_modes & lib_modes)
    # adducts seen per mode in query and in library
    a_add = sorted(set(f"{a}({'+' if m == 1 else '-'})" for a, m in zip(a_rows.adduct.astype(str), a_rows['mode'])))
    b_add = sorted(set(f"{a}({'+' if m == 1 else '-'})" for a, m in zip(b_rows.adduct.astype(str), b_rows['mode'])))
    # neutral-mass reachability in the same mode (cross-adduct), any library entry of that structure
    q_same_mode_adducts = sorted(set(a for a, m in zip(g.adduct, g['mode']) if m in lib_modes))
    only_nh4_fa = len(q_same_mode_adducts) > 0 and set(q_same_mode_adducts) <= {'[M+NH4]+', '[M+CH2O2-H]-'}
    q_all_only_nh4_fa = set(g.adduct) <= {'[M+NH4]+', '[M+CH2O2-H]-'}
    # best cosine vs B references of the same structure and same mode (cross adduct), cell_29 query filter
    best = (0.0, 0, None, None)
    for _, s in g.iterrows():
        qm = np.asarray(s.ms2_mzs, float); qi = np.asarray(s.ms2_normalized_intensities, float)
        ok = (qm > 0) & (qi > 0) & (qm <= s.prec_h + 0.5)
        qm, qi = qm[ok], qi[ok]; o = np.argsort(qm); qm, qi = qm[o], qi[o]
        for _, r in b_rows[b_rows['mode'] == s['mode']].iterrows():
            rm = np.asarray(r.mzs, float); ri = np.asarray(r.intensities, float)
            okr = (rm > 0) & (ri > 0); rm, ri = rm[okr], ri[okr]; o = np.argsort(rm); rm, ri = rm[o], ri[o]
            c, n = cosine(qm, qi, rm, ri)
            if n >= 4 and c > best[0]:
                best = (c, n, s.adduct, str(r.adduct))
    # classification
    if not same_mode:
        cls = 'POLARITY: library only in the other ion mode'
    else:
        cls = 'ADDUCT (same mode, different precursor ion)'
    rows.append(dict(key=k, M=round(M, 4), query=q_desc, q_modes=''.join(sorted('+' if m == 1 else '-' for m in q_modes)),
                     A_n=len(a_rows), A_adducts=','.join(a_add), B_n=len(b_rows), B_adducts=','.join(b_add),
                     lib_modes=''.join(sorted('+' if m == 1 else '-' for m in lib_modes)), cls=cls,
                     q_same_mode_adducts=','.join(q_same_mode_adducts), only_NH4_FA_in_shared_mode=only_nh4_fa,
                     all_query_NH4_FA=q_all_only_nh4_fa,
                     B_best_cos=round(best[0], 3), B_best_npk=best[1], B_best_pair=f'{best[2]} vs {best[3]}' if best[2] else ''))
df = pd.DataFrame(rows)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70)
print(df[['key', 'M', 'query', 'lib_modes', 'A_n', 'A_adducts', 'B_n', 'B_adducts']].to_string())
print()
print(df[['key', 'cls', 'q_same_mode_adducts', 'only_NH4_FA_in_shared_mode', 'all_query_NH4_FA', 'B_best_cos', 'B_best_npk', 'B_best_pair']].to_string())
print()
print('classes:', df.cls.value_counts().to_dict())
print('only NH4/FA in the shared mode:', int(df.only_NH4_FA_in_shared_mode.sum()), '| all query spectra NH4/FA:', int(df.all_query_NH4_FA.sum()))
print('B cosine >= 0.80 (>=4 peaks):', int((df.B_best_cos >= 0.80).sum()), '| >= 0.72:', int((df.B_best_cos >= 0.72).sum()))
df.to_csv(OUT + '/ext16_detail.csv', index=False)
