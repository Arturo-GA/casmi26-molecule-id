"""Chemistry-rule signals (wave 1, CPU) for sigbench_20261202 (research domain E).

Each rule compares a structural property of the candidate (SMARTS counts, RDKit) with a spectral
observation of the query (relative intensity of a characteristic neutral loss from the precursor or of
a diagnostic ion). Signs follow the cited chemistry; nothing is fitted on bench labels.
Signals are 0 when the rule does not apply, so they are evaluated overall and on the applicable subset.

  E07 dehydration-site-aware precursors   -> ch_dehyd   (dehydrated adducts need a labile OH/COOH)
  E07b water-loss consistency             -> ch_water   (strong H2O loss from precursor vs n(OH,COOH))
  E09 radical-loss capacity               -> ch_radical (odd-electron losses vs ArOMe / nitro / quinone)
  E10 methyl-radical ladders              -> ch_ladder  (ladder length vs n(ArOMe))
  E11 vicinal OH/OMe ortho effect         -> ch_ortho   (CH3OH loss vs ortho ArOH/ArOMe pairs)
  E15 C- vs O-glycosides                  -> ch_glyco   (cross-ring vs glycosidic losses)
  E17 sulfate type                        -> ch_sulf    (SO3 loss / HSO4- ions vs sulfate class)
  E16 4-acyl quinic esters                -> ch_quinic  (m/z 173 vs 191, negative mode)
  A11/MESSAR-lite group/loss consistency  -> ch_nloss   (observed functional-group neutral losses)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TOL_DA, TOL_PPM = 0.01, 15.0

SMARTS = {
    'oh_any': '[OX2H][#6]',
    'oh_tert': '[CX4;H0]([#6])([#6])([#6])[OX2H]',
    'oh_allyl': '[OX2H][CX4][CX3]=[CX3]',
    'oh_benzyl': '[OX2H][CX4]c',
    'oh_bcarb': '[OX2H][CX4][CX4][CX3]=O',
    'cooh': '[CX3](=O)[OX2H1]',
    'arome': 'c[OX2][CH3]',
    'arome_ortho_oh': 'c([OX2][CH3]):c[OX2H]',
    'nitro': '[N+](=O)[O-]',
    'quinone': 'O=C1C=CC(=O)C=C1',
    'phenol': 'c[OX2H]',
    'mdo': 'c1cc2OCOc2cc1',
    'o_glyco': '[#6][OX2][CX4;R]1[OX2;R][CX4;R][CX4;R][CX4;R][CX4;R]1',
    'o_glyco_f': '[#6][OX2][CX4;R]1[OX2;R][CX4;R][CX4;R][CX4;R]1',
    'c_glyco': 'c[CX4;R]1[OX2;R][CX4;R][CX4;R][CX4;R][CX4;R]1',
    'sulf_aryl': 'c[OX2]S(=O)(=O)[OX2H1,OX1-]',
    'sulf_alkyl': '[CX4][OX2]S(=O)(=O)[OX2H1,OX1-]',
    'sulfamate': '[NX3]S(=O)(=O)[OX2H1,OX1-]',
    'quinic4': '[CX4;R]1([OX2H])[CX4;R][CX4;R]([OX2H,OX2])[CX4;R]([OX2][CX3]=O)[CX4;R]([OX2H,OX2])[CX4;R]1',
    'quinic_core': 'OC1(C(=O)O)CC(O)C(O)C(O)C1',
    'acetyl': '[CH3][CX3](=O)[OX2][#6]',
    'amine_prim': '[NX3;H2][CX4]',
    'ome_any': '[#6][OX2][CH3]',
}
_PATS = None


def _pats():
    global _PATS
    if _PATS is None:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
        _PATS = {k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()}
        bad = [k for k, v in _PATS.items() if v is None]
        assert not bad, bad
    return _PATS


def struct_counts(smiles_list):
    from rdkit import Chem
    pats = _pats()
    rows = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            rows.append({k: np.nan for k in pats})
            continue
        rows.append({k: len(m.GetSubstructMatches(p)) for k, p in pats.items()})
    return pd.DataFrame(rows)


# neutral losses (Da) measured from the precursor m/z
LOSS = dict(h2o=18.010565, h2o2=36.021129, ch3r=15.023475, och3r=31.018390, ohr=17.002740, no2r=45.992904,
            ch3oh=32.026215, hex=162.052824, dhex=146.057909, pen=132.042259, glca=176.032088,
            x120=120.042259, x90=90.031694, x60=60.021129, so3=79.956815, co2=43.989829, nh3=17.026549,
            ketene=42.010565, acoh=60.021129)
IONS_NEG = dict(hso4=96.960106, so4r=95.952281, so3m=79.956815, q173=173.045547, q191=191.056112)


def _rel(mz, it, target):
    t = max(TOL_DA, target * TOL_PPM * 1e-6)
    j = np.searchsorted(mz, target)
    best = 0.0
    for k in (j - 1, j, j + 1):
        if 0 <= k < len(mz) and abs(mz[k] - target) <= t:
            best = max(best, float(it[k]))
    return best


def query_features(spectra: pd.DataFrame) -> pd.DataFrame:
    """Per qid: max relative intensity of each loss (from precursor) and diagnostic ion, plus adduct flags."""
    rows = []
    for qid, sub in spectra.groupby('qid'):
        f = {k: 0.0 for k in LOSS}
        f.update({k: 0.0 for k in IONS_NEG})
        f['dehyd_adduct'] = 0.0
        f['ladder'] = 0.0
        f['neg'] = 0.0
        for mz, it, prec, ad, mode in zip(sub.mz, sub.it, sub.prec, sub.adduct, sub['mode']):
            mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
            if len(mz) == 0:
                continue
            o = np.argsort(mz); mz = mz[o]; it = it[o] / max(it.max(), 1e-12)
            for k, d in LOSS.items():
                f[k] = max(f[k], _rel(mz, it, prec - d))
            if mode < 0:
                f['neg'] = 1.0
                for k, d in IONS_NEG.items():
                    f[k] = max(f[k], _rel(mz, it, d))
            if '-H2O' in str(ad) or '-2H2O' in str(ad):
                f['dehyd_adduct'] = 1.0
            # methyl-radical ladder: consecutive losses of 15.0235 (allow interleaved CO 27.9949)
            steps = 0
            cur = prec
            for _ in range(4):
                nxt = cur - LOSS['ch3r']
                if _rel(mz, it, nxt) > 0.01:
                    steps += 1; cur = nxt
                else:
                    break
            f['ladder'] = max(f['ladder'], float(steps))
        f['qid'] = qid
        rows.append(f)
    return pd.DataFrame(rows).set_index('qid')


def compute(c: pd.DataFrame, spectra: pd.DataFrame, top_mask: np.ndarray) -> pd.DataFrame:
    sub = c.loc[top_mask, ['qid', 'smiles']]
    uniq = pd.unique(sub.smiles.values)
    sc = struct_counts(uniq)
    sc.index = uniq
    S = sc.loc[sub.smiles.values].reset_index(drop=True)
    S.index = sub.index
    Q = query_features(spectra).reindex(sub.qid.values)
    Q.index = sub.index
    out = pd.DataFrame(index=c.index, dtype='float64')
    labile = (S.oh_tert + S.oh_allyl + S.oh_benzyl + S.oh_bcarb + S.cooh) > 0
    anyoh = (S.oh_any + S.cooh) > 0
    # E07: dehydrated precursor adducts need a labile OH (or at least any OH/COOH)
    out.loc[sub.index, 'ch_dehyd'] = np.where(Q.dehyd_adduct > 0, np.where(labile, 1.0, np.where(anyoh, 0.0, -1.0)), 0.0)
    # E07b: strong water loss from the precursor needs OH / COOH
    wl = np.clip(Q.h2o.values + 0.5 * Q.h2o2.values, 0, 1)
    out.loc[sub.index, 'ch_water'] = np.where(wl > 0.05, np.where(anyoh, 1.0, -1.0) * wl, 0.0)
    # E09: odd-electron losses need radical capacity (ArOMe, nitroarene, quinone, polyphenol)
    rad = np.clip(Q.ch3r.values + Q.och3r.values + Q.ohr.values + Q.no2r.values, 0, 1)
    cap = (S.arome + S.nitro + S.quinone + (S.phenol >= 3).astype(int) + S.mdo) > 0
    out.loc[sub.index, 'ch_radical'] = np.where(rad > 0.05, np.where(cap, 1.0, -1.0) * rad, 0.0)
    # E10: methyl-radical ladder of length L needs >= L aromatic methoxy groups
    L = Q.ladder.values
    out.loc[sub.index, 'ch_ladder'] = np.where(L >= 2, np.where(S.arome.values >= L, 1.0, np.where(S.arome.values > 0, -0.5, -1.0)), 0.0)
    # E11: CH3OH loss with ortho ArOH/ArOMe; radical CH3 loss without it
    m32 = Q.ch3oh.values; m15 = Q.ch3r.values
    orth = S.arome_ortho_oh.values > 0
    e11 = np.zeros(len(sub))
    e11 = np.where((m32 > 0.05) & (S.ome_any.values > 0), np.where(orth, 1.0, -0.5), e11)
    e11 = np.where((m32 <= 0.01) & (m15 > 0.05) & (S.arome.values > 0), np.where(orth, -0.5, 0.5), e11)
    out.loc[sub.index, 'ch_ortho'] = e11
    # E15: C-glycosides lose 120/90 (cross-ring), O-glycosides lose the whole sugar (162/146/132/176)
    xr = np.maximum(Q.x120.values, Q.x90.values)
    gl = np.maximum.reduce([Q.hex.values, Q.dhex.values, Q.pen.values, Q.glca.values])
    cg = S.c_glyco.values > 0; og = (S.o_glyco.values + S.o_glyco_f.values) > 0
    e15 = np.zeros(len(sub))
    app = (xr > 0.05) | (gl > 0.05)
    e15 = np.where(app & cg & ~og, np.where(xr > gl, 1.0, -1.0), e15)
    e15 = np.where(app & og & ~cg, np.where(gl >= xr, 1.0, -1.0), e15)
    e15 = np.where(app & ~og & ~cg & (gl > 0.2), -1.0, e15)
    out.loc[sub.index, 'ch_glyco'] = e15
    # E17: sulfate classes (negative mode); aryl/enol -> SO3 loss; alkyl -> HSO4- 97 > 96; sulfamate -> 80 only
    neg = Q.neg.values > 0
    so3 = Q.so3.values; i97 = Q.hso4.values; i96 = Q.so4r.values; i80 = Q.so3m.values
    sa = S.sulf_aryl.values > 0; sk = S.sulf_alkyl.values > 0; sm = S.sulfamate.values > 0
    anys = sa | sk | sm
    e17 = np.zeros(len(sub))
    sig = neg & ((so3 > 0.05) | (i97 > 0.05) | (i80 > 0.05))
    e17 = np.where(sig & ~anys, -1.0, e17)
    e17 = np.where(sig & sa, np.where(so3 > 0.05, 1.0, 0.0), e17)
    e17 = np.where(sig & sk, np.where(i97 > i96, 1.0, 0.0), e17)
    e17 = np.where(sig & sm, np.where((i80 > 0.05) & (i97 < 0.02), 1.0, 0.0), e17)
    out.loc[sub.index, 'ch_sulf'] = e17
    # E16: 4-acyl quinic esters give 173 base peak, 3-/5-acyl give 191
    q4 = S.quinic4.values > 0; qc = S.quinic_core.values > 0
    r = Q.q173.values - Q.q191.values
    app16 = neg & ((Q.q173.values > 0.1) | (Q.q191.values > 0.1))
    out.loc[sub.index, 'ch_quinic'] = np.where(app16 & qc, np.where(q4, np.sign(r), -np.sign(r)), 0.0)
    # A11-lite: observed functional-group neutral losses explained by the candidate's groups
    cons = np.zeros(len(sub)); tot = np.zeros(len(sub))
    for loss, ok in [('h2o', anyoh), ('co2', S.cooh.values > 0), ('nh3', S.amine_prim.values > 0),
                     ('ch3oh', S.ome_any.values > 0), ('acoh', S.acetyl.values > 0), ('ketene', S.acetyl.values > 0),
                     ('hex', og), ('dhex', og), ('pen', og), ('glca', og), ('so3', anys)]:
        v = Q[loss].values
        cons += np.where(np.asarray(ok), v, -v); tot += v
    out.loc[sub.index, 'ch_nloss'] = np.where(tot > 0.05, cons / np.maximum(tot, 1e-9), 0.0)
    return out
