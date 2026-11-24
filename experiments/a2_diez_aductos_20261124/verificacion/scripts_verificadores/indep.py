"""Independent re-implementation of the A2(a) gates (scratch only; no third-party code executed, no repo file touched).
Constants retyped from the decoded third-party sources (chem.py v3/v4b element masses, cell_23 _ADD, vt_core ERR_*,
cell_29 _ADD / window / veto, fragcaps / frag2)."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')
ROOT = Path(r'C:\Kaggle\CASMI 2026')
OUT = Path(__file__).parent
RUN = ROOT / 'experiments/a2_diez_aductos_20261124/runs/20261124T221306Z_oculto_np'

# chem.py (v3 == v4b) element masses and electron; delta = formula_delta - sign*z*E
Hm, Em, Cm, Nm, Om = 1.00782503207, 0.00054857990, 12.0, 14.0030740048, 15.9949146196
NAm, Km, CLm = 22.9897692809, 38.96370668, 34.96885268
H2O = 2 * Hm + Om
def ad(fd, sign):
    return fd - sign * Em
DCHEM = {'[M+H]+': ad(Hm, 1), '[M+NH4]+': ad(Nm + 4 * Hm, 1), '[M+Na]+': ad(NAm, 1), '[M+K]+': ad(Km, 1),
         '[M-H2O+H]+': ad(Hm - H2O, 1), '[M-2H2O+H]+': ad(Hm - 2 * H2O, 1), '[M-H]-': ad(-Hm, -1),
         '[M-H2O-H]-': ad(-Hm - H2O, -1), '[M+CH2O2-H]-': ad(Cm + 2 * Hm + 2 * Om - Hm, -1), '[M+Cl]-': ad(CLm, -1)}
C23 = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
       '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}
# cell_29 _ADD: neutral = prec + off
C29 = {'[M+H]+': -1.007276, '[M+NH4]+': -18.033823, '[M-H2O+H]+': -1.007276 + 18.010565, '[M-2H2O+H]+': -1.007276 + 36.02113,
       '[M+Na]+': -22.989218, '[M+K]+': -38.963158, '[M-H]-': 1.007276, '[M-H2O-H]-': 1.007276 + 18.010565,
       '[M+CH2O2-H]-': -44.998201, '[M+Cl]-': -34.969402}
KIT = ['[M+H]+', '[M-H]-', '[M+Na]+', '[M+K]+', '[M+NH4]+', '[M+Cl]-', '[M+FA-H]-', '[M+H-H2O]+', '[M+2H]2+', '[M-2H]2-']
WATER = {'[M-H2O+H]+', '[M-2H2O+H]+', '[M-H2O-H]-'}
TA = {'[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M+Cl]-'}
OBS = {'[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+'}
E_HID = 0.00054858


def load():
    cols = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'molecular_formula', 'adduct', 'ionization_mode', 'precursor_mz',
            'ms2_mzs', 'ms2_normalized_intensities']
    df = pq.read_table(ROOT / 'data/train.parquet', columns=cols,
                       filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas().reset_index(drop=True)
    tru = {}
    for s in df.normalized_smiles.unique():
        m = Chem.MolFromSmiles(s)
        tru[s] = (Descriptors.ExactMolWt(m), rdMolDescriptors.CalcMolFormula(m), Chem.GetFormalCharge(m))
    df['M'] = df.normalized_smiles.map(lambda s: tru[s][0])
    df['F'] = df.normalized_smiles.map(lambda s: tru[s][1])
    df['Q'] = df.normalized_smiles.map(lambda s: tru[s][2])
    df['pos'] = df.ionization_mode == 'positive'
    return df


def mol_table(df, conv):
    d = df.copy()
    d['prec'] = d.precursor_mz.astype(float) - (np.where(d.pos, E_HID, 0.0) if conv == 'hidden' else 0.0)
    d['nm'] = d.prec - d.adduct.map(DCHEM)
    d['nm23'] = d.prec - d.adduct.map(C23)
    d['nm29'] = d.prec + d.adduct.map(C29)
    rows = []
    for key, g in d.groupby('inchikey14', sort=False):
        M = g.M.iloc[0]
        T = float(np.median(g.nm))
        ads = g.adduct.tolist()
        sads = set(ads)
        r = dict(inchikey14=key, M=M, T=T, n=len(g))
        r['W10'] = (T * (1 - 1e-5) <= M) and (M <= T * (1 + 1e-5))
        r['W30'] = (T * (1 - 3e-5) <= M) and (M <= T * (1 + 3e-5))
        r['GEN'] = abs(M - T) <= max(0.004, T * 1e-5)
        e = (T - M) / M * 1e6
        r['VT'] = (-3.0 <= e) and (e <= 4.6)
        nm0 = g.nm.iloc[0]
        r['LOTUS'] = abs(M - nm0) <= nm0 * 15e-6
        x = g.nm23[np.isfinite(g.nm23) & (g.nm23 > 50)]
        if len(x):
            nm = float(np.median(x))
            ppm = (M - nm) / nm * 1e6
            dd = abs(ppm + 1.5)
            r.update(MP_has=True, MP_ppm=ppm, MP_pen=dd > 3, MP_r1=dd > 5,
                     MP_penval=0.0 if dd <= 3 else -0.15 * min(1.0, (dd - 3) / 5))
        else:
            r.update(MP_has=False, MP_ppm=np.nan, MP_pen=False, MP_r1=False, MP_penval=0.0)
        r['KIT_any'] = any(a not in KIT for a in ads)
        r['KIT_all'] = all(a not in KIT for a in ads)
        r['N1C_none'] = not (sads & {'[M+H]+', '[M-H]-'})
        ice = any(p and a in ('[M+H]+', '[M+Na]+') for a, p in zip(ads, g.pos))
        h1 = '[M+H]+' in sads
        n1 = (not h1) and any(p and a in ('[M+NH4]+', '[M-H2O+H]+') for a, p in zip(ads, g.pos))
        r.update(ICE=ice, GLH1=h1, N1P=n1, FGAP=not (ice or h1 or n1))
        r['AP_q'] = bool(sads & TA)
        r['AP_zero'] = r['AP_q'] and not (sads & OBS)
        # merged per polarity: all tie-break choices
        inc_first, inc_any, inc_all = False, False, True
        anyp = False
        for pol, gg in g.groupby('ionization_mode', sort=False):
            a2 = gg.adduct.tolist()
            c = Counter(a2)
            top = max(c.values())
            tied = [a for a in dict.fromkeys(a2) if c[a] == top]
            prec = float(np.median(gg.prec))
            flags = [abs(prec - DCHEM[a] - M) > 0.01 for a in tied]
            if len(c) > 1:
                anyp = True
                inc_first |= flags[0]
                inc_any |= any(flags)
            # inc_all: all tie choices inconsistent (lower bound)
        r['MERGED_first'] = inc_first
        r['MERGED_anytie'] = inc_any
        # lower bound: a polarity group counts only if every tied label is inconsistent
        lb = False
        for pol, gg in g.groupby('ionization_mode', sort=False):
            a2 = gg.adduct.tolist(); c = Counter(a2)
            if len(c) < 2:
                continue
            top = max(c.values()); tied = [a for a in c if c[a] == top]
            prec = float(np.median(gg.prec))
            if all(abs(prec - DCHEM[a] - M) > 0.01 for a in tied):
                lb = True
        r['MERGED_lb'] = lb
        lab = ads[0]
        prec = float(np.median(g.prec))
        r['E2M'] = abs(prec - DCHEM[lab] - M) > 0.01
        r['PC_ok'] = M >= 150.0000173
        r['over16'] = len(g) > 16
        r['Mv'] = float(np.median(g.nm29))
        rows.append(r)
    return d, pd.DataFrame(rows)


def main():
    df = load()
    # formula contrast promised by the protocol (not implemented in run.py)
    bad = df.drop_duplicates('inchikey14')
    bad = bad[bad.F != bad.molecular_formula]
    print('formula mismatches (RDKit vs molecular_formula):', len(bad), bad[['inchikey14', 'F', 'molecular_formula', 'Q']].head(10).to_dict('records'))
    print('charged truths:', int((df.drop_duplicates('inchikey14').Q != 0).sum()))
    nad = df.groupby('inchikey14').adduct.nunique().value_counts().sort_index().to_dict()
    print('molecules by n distinct adducts', nad)
    nsp = df.groupby('inchikey14').size()
    print('NP spectra/molecule', nsp.describe().to_dict(), nsp.value_counts().sort_index().to_dict())
    res = {}
    mols = {}
    for conv in ('train', 'hidden'):
        d, m = mol_table(df, conv)
        mols[conv] = (d, m)
        o = dict(W10_excl=int((~m.W10).sum()), W30_excl=int((~m.W30).sum()), GEN_excl=int((~m.GEN).sum()),
                 VT_excl=int((~m.VT).sum()), LOTUS_excl=int((~m.LOTUS).sum()),
                 MP_noprior=int((~m.MP_has).sum()), MP_pen=int(m.MP_pen.sum()), MP_r1=int(m.MP_r1.sum()),
                 MP_full=int((m.MP_penval <= -0.15 + 1e-12).sum()),
                 KIT_any=int(m.KIT_any.sum()), KIT_all=int(m.KIT_all.sum()), N1C_none=int(m.N1C_none.sum()),
                 ICE_not=int((~m.ICE).sum()), GL_h1=int(m.GLH1.sum()), N1P=int(m.N1P.sum()), FGAP=int(m.FGAP.sum()),
                 AP_notq=int((~m.AP_q).sum()), AP_zero=int(m.AP_zero.sum()),
                 MERGED_first=int(m.MERGED_first.sum()), MERGED_anytie_upper=int(m.MERGED_anytie.sum()),
                 MERGED_alltie_lower=int(m.MERGED_lb.sum()), E2M=int(m.E2M.sum()), PC_below=int((~m.PC_ok).sum()),
                 over16=int(m.over16.sum()))
        # per-adduct spectra
        d['e'] = (d.nm - d.M) / d.M * 1e6
        pa = {}
        for a, ga in d.groupby('adduct'):
            w10 = ~((d.loc[ga.index, 'M'] >= ga.nm * (1 - 1e-5)) & (d.loc[ga.index, 'M'] <= ga.nm * (1 + 1e-5)))
            vt = ~((ga.e >= -3.0) & (ga.e <= 4.6))
            pa[a] = dict(n=len(ga), W10=round(float(w10.mean()), 4), VT=round(float(vt.mean()), 4), med=round(float(ga.e.median()), 2))
        o['per_adduct'] = pa
        res[conv] = o
    print(json.dumps(res, indent=1))
    # compare with run output
    mc = pd.read_csv(RUN / 'molecules.csv')
    for conv in ('train', 'hidden'):
        _, m = mols[conv]
        a = mc[mc.conv == conv].set_index('inchikey14')
        b = m.set_index('inchikey14')
        pairs = [('W10_keep', 'W10'), ('GEN_keep', 'GEN'), ('VT_keep', 'VT'), ('LOTUS_keep', 'LOTUS'), ('MP_has_prior', 'MP_has'),
                 ('MP_rank1_vulnerable', 'MP_r1'), ('KIT_all_idx0', 'KIT_all'), ('FRAG_GAP_only', 'FGAP'),
                 ('MERGED_inconsistent', 'MERGED_first'), ('E2_MERGED_inconsistent', 'E2M'), ('PC_tier_ok', 'PC_ok')]
        for x, y in pairs:
            diff = (a.loc[b.index, x].astype(bool) != b[y].astype(bool)).sum()
            print(conv, x, 'mismatches', int(diff))
        dpen = ((a.loc[b.index, 'MP_penalty'] < 0) != b.MP_pen).sum()
        print(conv, 'MP_penalty<0 mismatches', int(dpen))
        print(conv, 'max |MP_ppm diff|', float(np.nanmax(np.abs(a.loc[b.index, 'MP_ppm'] - b.MP_ppm))))
    mols['hidden'][1].to_csv(OUT / 'indep_hidden.csv', index=False)
    mols['train'][1].to_csv(OUT / 'indep_train.csv', index=False)


if __name__ == '__main__':
    main()
