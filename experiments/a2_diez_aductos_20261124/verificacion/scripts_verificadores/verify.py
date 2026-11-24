"""Independent recomputation of A2(a) gate counts for the 250 enveda-np-examples molecules.

Written from PROTOCOL.txt (Anexo A) and the decoded third-party code only (no run.py / gates.py / common.py).
Outputs: my_metrics.json, my_molecules.csv (one row per molecule x convention) in this folder.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog('rdApp.*')
T0 = time.time()
OUT = r'C:\Users\Arturo\AppData\Local\Temp\claude\eb800354dc7f5661\bdeb9e28-9b75-4666-9d53-2a188cb062a0\scratchpad\a2_verify'
EXT_A = r'C:\Kaggle\CASMI 2026\research\external\extlib_gnps_full\ext_meta.parquet'
EXT_B = r'C:\Kaggle\CASMI 2026\.cache\r80_polarity\recovery_v1\mounts\casmi-2026-spectral-library-massbankharmonized\spectra.parquet'

ELECTRON = 0.00054858
# Anexo A shared neutral-mass table (proton convention, M = mz - d)
D = {'[M+H]+': 1.00727645, '[M+NH4]+': 18.03382555, '[M+Na]+': 22.98922070, '[M+K]+': 38.96315810,
     '[M-H2O+H]+': -17.00328823, '[M-2H2O+H]+': -35.01385292, '[M-H]-': -1.00727645, '[M-H2O-H]-': -19.01784114,
     '[M+CH2O2-H]-': 44.99820285, '[M+Cl]-': 34.96940126}
# ishan/cell_23 L10-11: the mass-prior's own 7-entry table
D23 = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
       '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}
MASS_CENTER, MASS_FREE, MASS_FULL, MASS_W, MASS_LEAD_OFF = -1.5, 3.0, 8.0, 0.15, 5.0   # ishan/cell_09 L43-44
VOCAB = ['[M+H]+', '[M-H]-', '[M+Na]+', '[M+K]+', '[M+NH4]+', '[M+Cl]-', '[M+FA-H]-', '[M+H-H2O]+', '[M+2H]2+', '[M-2H]2-']
NH2 = Chem.MolFromSmarts('[#7;H2,H3;!$([#7]-[#7,#8]);!$([#7]=*)]')     # fe_v4/fragcaps.py L16
COOH = Chem.MolFromSmarts('[CX3](=O)[OX2H1,OX1-]')                       # fe_v4/fragcaps.py L14
L_NH3, L_CH2O2 = 17.026549, 46.005479                                     # fe_v4/fragcaps.py L46, L49
LOSS_TOL_DA, LOSS_TOL_PPM = 0.005, 10.0                                   # fe_v4/fams/frag2.py L96


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


df = pd.read_pickle(OUT + r'\np_rows.pkl')     # 1184 rows in train.parquet file order (verified contiguous)
assert len(df) == 1184
df['pos'] = df.ionization_mode.values == 'positive'
df['mode'] = np.where(df.pos, 1, -1)

# ---- truth per molecule (inchikey14) -------------------------------------------------------------------------
mols = list(dict.fromkeys(df.inchikey14.tolist()))
truth = {}
for k in mols:
    smis = list(dict.fromkeys(df.loc[df.inchikey14 == k, 'normalized_smiles'].tolist()))
    ms, nh2, cooh, forms = [], [], [], []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        ms.append(Descriptors.ExactMolWt(m)); forms.append(CalcMolFormula(m))
        nh2.append(len(m.GetSubstructMatches(NH2, maxMatches=255)) > 0)
        cooh.append(len(m.GetSubstructMatches(COOH, maxMatches=255)) > 0)
    assert max(ms) - min(ms) < 1e-9, (k, ms)
    truth[k] = dict(smiles=smis, M=ms[0], nh2=nh2, cooh=cooh, formula=forms,
                    mf_col=df.loc[df.inchikey14 == k, 'molecular_formula'].iloc[0])
n_formula_mismatch = sum(any(f != t['mf_col'] for f in t['formula']) for t in truth.values())
n_multi_smiles = {k: t['smiles'] for k, t in truth.items() if len(t['smiles']) > 1}
n_cap_disagree = {k: (t['nh2'], t['cooh']) for k, t in truth.items() if len(set(t['nh2'])) > 1 or len(set(t['cooh'])) > 1}
log('truth', len(truth), 'formula mismatches', n_formula_mismatch, 'multi-smiles', n_multi_smiles, 'cap disagreements', n_cap_disagree)

# ---- external libraries -----------------------------------------------------------------------------------------
A = pd.read_parquet(EXT_A, columns=['inchikey14', 'ionization_mode', 'precursor_mz', 'source_library', 'normalized_smiles', 'adduct'])
nist = A.source_library.astype(str).str.contains('NIST', case=False)
nist_cs = int(A.source_library.astype(str).str.contains('NIST').sum())
A = A[~nist].copy()
A['mode'] = np.where(A.ionization_mode.astype(str).str.lower().str.contains('pos'), 1, -1)
log('A rows without NIST', len(A), 'dropped', int(nist.sum()), '(case-sensitive', nist_cs, ')')

Bfull = pd.read_parquet(EXT_B, columns=['smiles', 'inchikey', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset'])
B = Bfull[(~Bfull.is_casmi_subset.astype(bool)) & Bfull.smiles.notna()].copy()
nvalid = np.array([int(((np.asarray(m, np.float64) > 0) & (np.asarray(i, np.float64) > 0)).sum()) if m is not None and i is not None else 0
                   for m, i in zip(B.mzs.values, B.intensities.values)])
B_pre_peak = len(B)
B = B[nvalid >= 3].copy()
B['mode'] = np.where(B.ion_mode.astype(str).str.lower().str.contains('pos'), 1, -1)
B['prec'] = B.exact_mass.astype(float) + 1.007276 * B['mode']
# structure identity: cell_29 L205-213 computes the InChIKey first block from the SMILES with RDKit
ukeys = {}
for s in B.smiles.unique():
    m = Chem.MolFromSmiles(s)
    try:
        ukeys[s] = Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception:
        ukeys[s] = None
B['key_rdkit'] = B.smiles.map(ukeys)
B['key_col'] = B.inchikey.astype(str).str[:14]
log('B rows (not casmi subset, smiles) ', B_pre_peak, '-> >=3 valid peaks', len(B), 'structures rdkit', B.key_rdkit.nunique(),
    'col', B.key_col.nunique(), 'rdkit!=col rows', int((B.key_rdkit != B.key_col).sum()))


def index_refs(keys, modes, precs):
    out = {}
    for k, m, p in zip(keys, modes, precs):
        if k is None or (isinstance(k, float) and np.isnan(k)):
            continue
        out.setdefault(k, []).append((int(m), float(p)))
    return out


IA = index_refs(A.inchikey14.values, A['mode'].values, A.precursor_mz.values)
IB_rd = index_refs(B.key_rdkit.values, B['mode'].values, B.prec.values)
IB_col = index_refs(B.key_col.values, B['mode'].values, B.prec.values)


def reach(refs, specs):
    """refs [(mode, prec)], specs [(mode, prec)]: some same-mode reference inside prec*10e-6 + 0.002 of some spectrum"""
    for qm, qp in specs:
        tol = qp * 10e-6 + 0.002
        for rm, rp in refs:
            if rm == qm and (qp - tol) <= rp <= (qp + tol):
                return True
    return False


# ---- per molecule x convention -----------------------------------------------------------------------------------
rows = []
spec_rows = []
for conv in ('train', 'hidden'):
    prec_all = df.precursor_mz.values - np.where((conv == 'hidden') & df.pos.values, ELECTRON, 0.0)
    for k in mols:
        idx = np.flatnonzero(df.inchikey14.values == k)
        sub = df.iloc[idx]
        prec = prec_all[idx]
        ads = sub.adduct.tolist()
        modes = sub['mode'].values
        M = truth[k]['M']
        r = dict(inchikey14=k, conv=conv, n_spectra=len(idx), n_adducts=len(set(ads)), M=M)
        # (1) shared neutral mass, W10 / VT / LOTUS
        nm = np.array([p - D.get(a, np.nan) for p, a in zip(prec, ads)])
        fin = nm[np.isfinite(nm)]
        target = float(np.median(fin))
        r['target'] = target
        r['target_ppm'] = (target - M) / M * 1e6
        r['W10_keep'] = abs(M - target) <= target * 10e-6
        r['W30_keep'] = abs(M - target) <= target * 30e-6
        r['GEN_keep'] = abs(M - target) <= max(0.004, target * 10e-6)
        r['VT_keep'] = -3.0 <= (target - M) / M * 1e6 <= 4.6
        r['VT_keep_ss'] = (target / (1 + 4.6e-6)) <= M <= (target / (1 - 3.0e-6))     # vt_core.window searchsorted form
        nm1 = float(nm[0])
        r['LOTUS_nm_first'] = nm1
        r['LOTUS_keep'] = bool(np.isfinite(nm1) and nm1 > 50 and (nm1 - nm1 * 15e-6) <= M <= (nm1 + nm1 * 15e-6))
        r['max_dev_from_median_da'] = float(np.max(np.abs(fin - target)))
        # (2) cell-23 mass prior
        nm23 = np.array([p - D23[a] if a in D23 else np.nan for p, a in zip(prec, ads)])
        ok23 = np.isfinite(nm23) & (nm23 > 50)
        r['MP_dropped_spectra'] = int((~np.isin(ads, list(D23))).sum())
        r['MP_water_only'] = bool(not any(a in D23 for a in ads))
        if ok23.any():
            nmm = float(np.median(nm23[ok23]))
            ppm = (M - nmm) / nmm * 1e6
            r['MP_has_prior'] = True
            r['MP_nm'] = nmm
            r['MP_ppm'] = ppm
            dd = abs(ppm - MASS_CENTER)
            r['MP_penalty'] = -MASS_W * min(1.0, (dd - MASS_FREE) / (MASS_FULL - MASS_FREE)) if dd > MASS_FREE else 0.0
            r['MP_penalised'] = dd > MASS_FREE
            r['MP_full_penalty'] = dd >= MASS_FULL
            r['MP_rank1_vulnerable'] = dd > MASS_LEAD_OFF
            for c in (-1.5, -1.0, -0.5, -0.25, 0.0, 0.5):
                r[f'scan_pen_{c}'] = abs(ppm - c) > MASS_FREE
                r[f'scan_r1_{c}'] = abs(ppm - c) > MASS_LEAD_OFF
        else:
            r['MP_has_prior'] = False
            r['MP_nm'] = np.nan
            r['MP_ppm'] = np.nan
            r['MP_penalty'] = 0.0
            r['MP_penalised'] = r['MP_full_penalty'] = r['MP_rank1_vulnerable'] = False
            for c in (-1.5, -1.0, -0.5, -0.25, 0.0, 0.5):
                r[f'scan_pen_{c}'] = False
                r[f'scan_r1_{c}'] = False
        # (3) model vocabularies / N-1c / simulators
        idx0 = [a not in VOCAB for a in ads]
        r['KIT_idx0_spectra'] = int(sum(idx0))
        r['KIT_any_idx0'] = bool(any(idx0))
        r['KIT_all_idx0'] = bool(all(idx0))
        r['N1C_node'] = bool(any(a in ('[M+H]+', '[M-H]-') for a in ads))
        has_h = any(a == '[M+H]+' for a in ads)
        r['ICE_covered'] = bool(any(m == 1 and a in ('[M+H]+', '[M+Na]+') for m, a in zip(modes, ads)))
        r['GL_H1'] = bool(has_h)
        r['GL_N1_proxy'] = bool((not has_h) and any(m == 1 and a in ('[M+NH4]+', '[M-H2O+H]+') for m, a in zip(modes, ads)))
        r['FRAG_GAP_only'] = not (r['ICE_covered'] or r['GL_H1'] or r['GL_N1_proxy'])
        r['APRIOR_y_all_zero'] = not any(a in ('[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+') for a in ads)
        r['E1_over16'] = len(idx) > 16
        r['E1_lost_adduct_after16'] = bool(set(ads) - set(ads[:16]))
        r['PC_tier_ok'] = M >= 150.0000173
        # (4) FPNet merged items
        for tag, lim in (('', None), ('_first16', 16)):
            sel = slice(0, lim)
            pp, aa, mm = prec[sel], ads[sel], modes[sel]
            incons = incons_nomix = mixed = False
            for md in (1, -1):
                g = [i for i in range(len(aa)) if mm[i] == md]
                if not g:
                    continue
                gp = float(np.median([pp[i] for i in g]))
                gad = [aa[i] for i in g]
                ad = max(gad, key=gad.count)
                imp = gp - D[ad]
                mix = len(set(gad)) > 1
                mixed |= mix
                if abs(imp - M) > 0.01:
                    incons_nomix = True
                    if mix:
                        incons = True
            r['MERGED_inconsistent' + tag] = incons
            r['MERGED_inconsistent_nomixcond' + tag] = incons_nomix
            r['MERGED_mixed_polarity_group' + tag] = mixed
        pm32 = float(np.median(prec.astype(np.float32)))
        pm64 = float(np.median(prec))
        r['E2_MERGED_inconsistent'] = abs(pm32 - D[ads[0]] - M) > 0.01
        r['E2_MERGED_inconsistent_f64'] = abs(pm64 - D[ads[0]] - M) > 0.01
        r['E2_MERGED_inconsistent_mixcond'] = r['E2_MERGED_inconsistent'] and len(set(ads)) > 1
        # (5) ExtLib reachability
        specs = list(zip(modes.tolist(), prec.tolist()))
        smodes = set(modes.tolist())
        ra = IA.get(k, [])
        r['EXT_struct_in_A'] = bool(ra)
        r['EXT_struct_in_A_same_mode'] = bool(any(m in smodes for m, _ in ra))
        r['EXT_reachable'] = reach(ra, specs)
        rb = IB_rd.get(k, [])
        r['EXTB_struct_in_B'] = bool(rb)
        r['EXTB_struct_in_B_same_mode'] = bool(any(m in smodes for m, _ in rb))
        r['EXTB_reachable'] = reach(rb, specs)
        rbc = IB_col.get(k, [])
        r['EXTB_struct_in_B_col'] = bool(rbc)
        r['EXTB_reachable_col'] = reach(rbc, specs)
        r['EXT_reachable_AB'] = r['EXT_reachable'] or r['EXTB_reachable']
        r['EXT_in_lib_but_unreachable'] = (r['EXT_struct_in_A'] or r['EXTB_struct_in_B']) and not r['EXT_reachable_AB']
        # (6) Engine-1 frag2 artifact
        for tag, adw, lm, capk in (('NH4', '[M+NH4]+', L_NH3, 'nh2'), ('FA', '[M+CH2O2-H]-', L_CH2O2, 'cooh')):
            n_sp = 0; partner = partner_pos = partner_prep = partner16 = False
            for j, (a, p) in enumerate(zip(ads, prec)):
                if a != adw:
                    continue
                n_sp += 1
                mz = np.asarray(sub.ms2_mzs.iloc[j], np.float64)
                it = np.asarray(sub.ms2_normalized_intensities.iloc[j], np.float64)
                tol = max(LOSS_TOL_DA, p * LOSS_TOL_PPM * 1e-6)
                loss = p - mz
                hit = (np.abs(loss - lm) <= tol) & (loss > 10.0)
                if hit.any():
                    partner = True
                    if j < 16:
                        partner16 = True
                if (hit & (it > 0)).any():
                    partner_pos = True
                # prep_query(mz, it, 0.002, 128, 1.0, False): keep it >= 0.002*max, then the 128 most intense
                mx = it.max() if len(it) else 0.0
                if mx > 0:
                    keep = np.flatnonzero(it >= 0.002 * mx)
                    if len(keep) > 128:
                        o = np.argsort(it[keep])[len(keep) - 128:]
                        keep = np.sort(keep[o])
                    if hit[keep].any():
                        partner_prep = True
            capv = truth[k][capk]
            r[f'ART_{tag}_spectra'] = n_sp
            r[f'ART_{tag}_partner_peak'] = partner
            r[f'ART_{tag}_partner_peak_posint'] = partner_pos
            r[f'ART_{tag}_partner_peak_prep'] = partner_prep
            r[f'ART_{tag}_partner_peak_first16'] = partner16
            r[f'ART_{tag}_truth_has_cap'] = bool(capv[0])
            r[f'ART_{tag}_truth_has_cap_all_smiles'] = list(capv)
        rows.append(r)
        # per spectrum
        for j, (a, p, m_) in enumerate(zip(ads, prec, modes)):
            nmi = p - D[a]
            spec_rows.append(dict(inchikey14=k, conv=conv, j=j, adduct=a, pos=bool(m_ == 1), nm_ppm=(nmi - M) / M * 1e6,
                                  W10_keep=abs(M - nmi) <= nmi * 10e-6, VT_keep=-3.0 <= (nmi - M) / M * 1e6 <= 4.6,
                                  in_cell23=a in D23, kit_idx0=a not in VOCAB))
    log('conv', conv, 'done')

mo = pd.DataFrame(rows)
sp = pd.DataFrame(spec_rows)
mo.to_csv(OUT + r'\my_molecules.csv', index=False)
sp.to_csv(OUT + r'\my_spectra.csv', index=False)


def q(x, ps):
    return {str(p): round(float(np.quantile(x, p)), 2) for p in ps}


summary = {}
for conv in ('train', 'hidden'):
    m = mo[mo.conv == conv]
    s = sp[sp.conv == conv]
    pr = m[m.MP_has_prior]
    out = dict(
        molecules=len(m),
        W10_excluded=int((~m.W10_keep).sum()), W30_excluded=int((~m.W30_keep).sum()), GEN_excluded=int((~m.GEN_keep).sum()),
        VT_excluded=int((~m.VT_keep).sum()), VT_excluded_searchsorted_form=int((~m.VT_keep_ss).sum()),
        LOTUS_excluded=int((~m.LOTUS_keep).sum()),
        target_ppm_quantiles=q(m.target_ppm, [0.01, 0.025, 0.05, 0.5, 0.95, 0.975, 0.99]),
        max_dev_from_median_gt_0_01Da=int((m.max_dev_from_median_da > 0.01).sum()),
        MP=dict(no_prior=int((~m.MP_has_prior).sum()), water_only=int(m.MP_water_only.sum()),
                molecules_with_dropped_spectra=int((m.MP_dropped_spectra > 0).sum()),
                truth_penalised=int(m.MP_penalised.sum()), truth_full_penalty=int(m.MP_full_penalty.sum()),
                rank1_vulnerable=int(m.MP_rank1_vulnerable.sum()),
                ppm_quantiles=q(pr.MP_ppm, [0.025, 0.5, 0.975])),
        KIT=dict(spectra_idx0=int(s.kit_idx0.sum()), spectra=len(s), molecules_any_idx0=int(m.KIT_any_idx0.sum()),
                 molecules_all_idx0=int(m.KIT_all_idx0.sum())),
        N1C_no_node=int((~m.N1C_node).sum()),
        ICE_not_covered=int((~m.ICE_covered).sum()),
        GL=dict(h1=int(m.GL_H1.sum()), n1_proxy=int(m.GL_N1_proxy.sum()), frag_gap_only=int(m.FRAG_GAP_only.sum())),
        APRIOR_y_all_zero=int(m.APRIOR_y_all_zero.sum()),
        PC_tier_below_floor=int((~m.PC_tier_ok).sum()),
        E1_over16=dict(molecules=int(m.E1_over16.sum()), lost_adduct=int(m.E1_lost_adduct_after16.sum())),
        MERGED=dict(per_polarity_inconsistent=int(m.MERGED_inconsistent.sum()),
                    per_polarity_inconsistent_without_mix_condition=int(m.MERGED_inconsistent_nomixcond.sum()),
                    per_polarity_inconsistent_first16=int(m.MERGED_inconsistent_first16.sum()),
                    mixed_adduct_polarity_group=int(m.MERGED_mixed_polarity_group.sum()),
                    engine2_inconsistent=int(m.E2_MERGED_inconsistent.sum()),
                    engine2_inconsistent_float64=int(m.E2_MERGED_inconsistent_f64.sum()),
                    engine2_inconsistent_with_mix_condition=int(m.E2_MERGED_inconsistent_mixcond.sum())),
        EXT=dict(struct_in_A=int(m.EXT_struct_in_A.sum()), struct_in_A_same_mode=int(m.EXT_struct_in_A_same_mode.sum()),
                 reachable_A=int(m.EXT_reachable.sum()), struct_in_B=int(m.EXTB_struct_in_B.sum()),
                 struct_in_B_same_mode=int(m.EXTB_struct_in_B_same_mode.sum()),
                 reachable_B=int(m.EXTB_reachable.sum()), struct_in_B_inchikey_column=int(m.EXTB_struct_in_B_col.sum()),
                 reachable_B_inchikey_column=int(m.EXTB_reachable_col.sum()),
                 reachable_A_or_B=int(m.EXT_reachable_AB.sum()), in_lib_but_unreachable=int(m.EXT_in_lib_but_unreachable.sum())),
        ART={tag: dict(molecules=int((m[f'ART_{tag}_spectra'] > 0).sum()),
                       partner_peak=int(m[f'ART_{tag}_partner_peak'].sum()),
                       partner_peak_positive_intensity=int(m[f'ART_{tag}_partner_peak_posint'].sum()),
                       partner_peak_after_prep_query=int(m[f'ART_{tag}_partner_peak_prep'].sum()),
                       partner_peak_first16_spectra=int(m[f'ART_{tag}_partner_peak_first16'].sum()),
                       truth_has_cap=int((m[f'ART_{tag}_partner_peak'] & m[f'ART_{tag}_truth_has_cap']).sum()),
                       truth_lacks_cap=int((m[f'ART_{tag}_partner_peak'] & ~m[f'ART_{tag}_truth_has_cap']).sum()),
                       truth_lacks_cap_after_prep_query=int((m[f'ART_{tag}_partner_peak_prep'] & ~m[f'ART_{tag}_truth_has_cap']).sum()))
             for tag in ('NH4', 'FA')},
        per_adduct_spectra={a: dict(n=int(len(g)), W10_excl=round(float((~g.W10_keep).mean()), 4),
                                    VT_excl=round(float((~g.VT_keep).mean()), 4),
                                    nm_ppm_median=round(float(g.nm_ppm.median()), 2),
                                    nm_ppm_p2_5=round(float(np.quantile(g.nm_ppm, 0.025)), 2),
                                    nm_ppm_p97_5=round(float(np.quantile(g.nm_ppm, 0.975)), 2))
                            for a, g in s.groupby('adduct')},
    )
    if conv == 'hidden':
        out['mass_centre_scan'] = {str(c): dict(penalised=int(m[f'scan_pen_{c}'].sum()), rank1_vulnerable=int(m[f'scan_r1_{c}'].sum()))
                                   for c in (-1.5, -1.0, -0.5, -0.25, 0.0, 0.5)}
    summary[conv] = out
summary['context'] = dict(extlib_A_rows_without_nist=int(len(A)), nist_rows_case_insensitive=int(nist.sum()),
                          nist_rows_case_sensitive=nist_cs, massbank_B_rows=int(len(B)), massbank_B_rows_before_peak_filter=int(B_pre_peak),
                          B_structures_rdkit=int(B.key_rdkit.nunique()), B_structures_inchikey_col=int(B.key_col.nunique()),
                          A_structures=int(A.inchikey14.nunique()),
                          truth_formula_mismatches=n_formula_mismatch, multi_smiles_molecules=n_multi_smiles,
                          cap_disagreements_between_smiles=n_cap_disagree, seconds=round(time.time() - T0, 1))
with open(OUT + r'\my_metrics.json', 'w') as f:
    json.dump(summary, f, indent=1, default=str)
log('written')
print(json.dumps({c: {k: v for k, v in summary[c].items() if k != 'per_adduct_spectra'} for c in ('train', 'hidden')}, indent=1, default=str))
print(json.dumps(summary['context'], indent=1, default=str))
