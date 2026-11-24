"""Compare my per-molecule recomputation with the audit's molecules.csv / spectra.csv / metrics.json."""
import json
import numpy as np
import pandas as pd

OUT = r'C:\Users\Arturo\AppData\Local\Temp\claude\eb800354dc7f5661\bdeb9e28-9b75-4666-9d53-2a188cb062a0\scratchpad\a2_verify'
RUN = r'C:\Kaggle\CASMI 2026\experiments\a2_diez_aductos_20261124\runs\20261124T221306Z_oculto_np'

mine = pd.read_csv(OUT + r'\my_molecules.csv')
aud = pd.read_csv(RUN + r'\molecules.csv')
print('audit rows', len(aud), aud.conv.value_counts().to_dict())
key = ['inchikey14', 'conv']
assert not aud.duplicated(key).any() and not mine.duplicated(key).any()
j = aud.merge(mine, on=key, how='outer', suffixes=('_a', '_m'), indicator=True)
print('merge', j._merge.value_counts().to_dict())


def tobool(s):
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().map({'true': True, 'false': False, '1': True, '0': False})


bool_cols = [('W10_keep', 'W10_keep'), ('W30_keep', 'W30_keep'), ('GEN_keep', 'GEN_keep'), ('VT_keep', 'VT_keep'),
             ('LOTUS_keep', 'LOTUS_keep'), ('MP_has_prior', 'MP_has_prior'), ('MP_rank1_vulnerable', 'MP_rank1_vulnerable'),
             ('MP_water_only', 'MP_water_only'), ('KIT_all_idx0', 'KIT_all_idx0'), ('N1C_node', 'N1C_node'),
             ('ICE_covered', 'ICE_covered'), ('GL_H1', 'GL_H1'), ('GL_N1_proxy', 'GL_N1_proxy'), ('FRAG_GAP_only', 'FRAG_GAP_only'),
             ('APRIOR_y_all_zero', 'APRIOR_y_all_zero'), ('MERGED_inconsistent', 'MERGED_inconsistent'),
             ('MERGED_mixed_polarity_group', 'MERGED_mixed_polarity_group'), ('E2_MERGED_inconsistent', 'E2_MERGED_inconsistent'),
             ('PC_tier_ok', 'PC_tier_ok'), ('E1_over16', 'E1_over16'), ('E1_lost_adduct_after16', 'E1_lost_adduct_after16'),
             ('ART_NH4_partner_peak', 'ART_NH4_partner_peak'), ('ART_NH4_truth_has_nh2', 'ART_NH4_truth_has_cap'),
             ('ART_FA_partner_peak', 'ART_FA_partner_peak'), ('ART_FA_truth_has_cooh', 'ART_FA_truth_has_cap'),
             ('EXT_struct_in_A', 'EXT_struct_in_A'), ('EXT_struct_in_A_same_mode', 'EXT_struct_in_A_same_mode'),
             ('EXT_reachable', 'EXT_reachable'), ('EXTB_struct_in_B', 'EXTB_struct_in_B'), ('EXTB_reachable', 'EXTB_reachable'),
             ('EXT_reachable_AB', 'EXT_reachable_AB')]
res = {}
for ca, cm in bool_cols:
    a = tobool(j[ca + ('_a' if ca + '_a' in j else '')] if ca + '_a' in j else j[ca])
    m = tobool(j[cm + '_m'] if cm + '_m' in j else j[cm])
    diff = j.loc[a.values != m.values, key]
    res[ca] = int(len(diff))
    if len(diff):
        print('DIFF', ca, len(diff), diff.head(10).values.tolist())
print('boolean per-molecule disagreements:', res)

int_cols = [('n_spectra', 'n_spectra'), ('n_adducts', 'n_adducts'), ('MP_dropped_spectra', 'MP_dropped_spectra'),
            ('KIT_idx0_spectra', 'KIT_idx0_spectra'), ('ART_NH4_spectra', 'ART_NH4_spectra'), ('ART_FA_spectra', 'ART_FA_spectra')]
for ca, cm in int_cols:
    a = j[ca + '_a'] if ca + '_a' in j else j[ca]
    m = j[cm + '_m'] if cm + '_m' in j else j[cm]
    print('int', ca, 'disagreements', int((a.values != m.values).sum()))

num_cols = [('M', 'M'), ('target_ppm', 'target_ppm'), ('MP_ppm', 'MP_ppm'), ('MP_penalty', 'MP_penalty'),
            ('max_dev_from_median_da', 'max_dev_from_median_da')]
for ca, cm in num_cols:
    a = (j[ca + '_a'] if ca + '_a' in j else j[ca]).astype(float).values
    m = (j[cm + '_m'] if cm + '_m' in j else j[cm]).astype(float).values
    both_nan = np.isnan(a) & np.isnan(m)
    d = np.where(both_nan, 0.0, np.abs(a - m))
    print('num', ca, 'max abs diff', float(np.nanmax(d)), 'nan mismatch', int((np.isnan(a) != np.isnan(m)).sum()))

# MP penalised: audit column MP_penalty < 0
pa = j['MP_penalty_a'].astype(float) < 0
pm = tobool(j['MP_penalised'])
print('MP penalised (penalty<0) disagreements', int((pa.values != pm.values).sum()))

# KIT any idx0 (audit: KIT_idx0_spectra > 0)
print('KIT any idx0 disagreements', int(((j['KIT_idx0_spectra_a'] > 0).values != tobool(j['KIT_any_idx0']).values).sum()))

# the molecule where the 16-spectrum cap changes the per-polarity merged verdict
x = mine[(mine.MERGED_inconsistent != mine.MERGED_inconsistent_first16)]
print('first16 merged change:', x[['inchikey14', 'conv', 'n_spectra', 'MERGED_inconsistent', 'MERGED_inconsistent_first16']].values.tolist())
x = mine[(mine.ART_NH4_partner_peak != mine.ART_NH4_partner_peak_prep) | (mine.ART_FA_partner_peak != mine.ART_FA_partner_peak_prep)]
print('prep_query partner change:', x[['inchikey14', 'conv', 'ART_NH4_partner_peak', 'ART_NH4_partner_peak_prep']].values.tolist())

# lists for the record
for conv in ('train', 'hidden'):
    m = mine[mine.conv == conv]
    print(conv, 'VT excluded', sorted(m.loc[~m.VT_keep, 'inchikey14']))
    print(conv, 'MP rank1 vulnerable', sorted(m.loc[m.MP_rank1_vulnerable, 'inchikey14']))
    print(conv, 'KIT all idx0', sorted(m.loc[m.KIT_all_idx0, 'inchikey14']))
    print(conv, 'PC tier below floor', sorted(m.loc[~m.PC_tier_ok, 'inchikey14']))

# per-spectrum comparison (spectra.csv has no molecule key: compare by order within convention)
sa = pd.read_csv(RUN + r'\spectra.csv')
sm = pd.read_csv(OUT + r'\my_spectra.csv')
print('spectra rows audit', len(sa), 'mine', len(sm))
for conv in ('train', 'hidden'):
    a = sa[sa.conv == conv].reset_index(drop=True)
    # audit order looks like molecules sorted by inchikey14, spectra in file order
    m = sm[sm.conv == conv].sort_values(['inchikey14', 'j'], kind='stable').reset_index(drop=True)
    same_adduct = (a.adduct.values == m.adduct.values).all()
    dppm = float(np.max(np.abs(a.nm_ppm.values - m.nm_ppm.values))) if same_adduct else None
    print(conv, 'adduct order equal', same_adduct, 'max |nm_ppm diff|', dppm,
          'W10 diff', int((tobool(a.W10_keep).values != m.W10_keep.values).sum()) if same_adduct else None,
          'VT diff', int((tobool(a.VT_keep).values != m.VT_keep.values).sum()) if same_adduct else None,
          'cell23 diff', int((tobool(a.in_cell23_table).values != m.in_cell23.values).sum()) if same_adduct else None,
          'kit diff', int((tobool(a.kit_idx0).values != m.kit_idx0.values).sum()) if same_adduct else None)

# metrics.json vs my_metrics.json, recursive on shared keys
A = json.load(open(RUN + r'\metrics.json'))['np_examples']
Mn = json.load(open(OUT + r'\my_metrics.json'))
ren = {'max_dev_from_median_gt_0.01Da': 'max_dev_from_median_gt_0_01Da'}
nd = []


def walk(a, m, path):
    if isinstance(a, dict):
        for k, v in a.items():
            km = ren.get(k, k)
            if isinstance(m, dict) and km in m:
                walk(v, m[km], path + [k])
            else:
                nd.append(('/'.join(path + [k]), 'not recomputed'))
    else:
        if isinstance(a, float) or isinstance(m, float):
            ok = abs(float(a) - float(m)) < 1e-9
        else:
            ok = a == m
        print(('OK  ' if ok else 'DIFF'), '/'.join(path), 'audit=', a, 'mine=', m)


for conv in ('train', 'hidden'):
    walk(A[conv], Mn[conv], [conv])
sc = json.load(open(RUN + r'\metrics.json'))['mass_centre_scan_hidden']
for c, v in sc.items():
    mm = Mn['hidden']['mass_centre_scan'][c]
    print(('OK  ' if (v['penalised'], v['rank1_vulnerable']) == (mm['penalised'], mm['rank1_vulnerable']) else 'DIFF'),
          'mass_centre_scan_hidden', c, 'audit=', (v['penalised'], v['rank1_vulnerable']), 'mine=', (mm['penalised'], mm['rank1_vulnerable']))
print('not recomputed:', nd)
