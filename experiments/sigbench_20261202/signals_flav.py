"""Flavonoid / glycoside chemistry rules (ideas E12, E13, E14) for sigbench_20261202.

  E12 retro-Diels-Alder diagnostic ions: for candidates with a flavone / flavonol / flavanone (aryl on C2) or
      isoflavone (aryl on C3) core, the 1,3A and 1,3B fragments are cut with RDKit (bonds O1-C2 and C3-C4) and
      their ions predicted (positive: capped fragment - 2H + H+; negative: capped fragment - 2H - H+). Positional
      isomers (OH / OMe on ring A vs ring B) predict different masses.
        fl_rda   max over spectra of the summed relative intensity at the two predicted ions (NaN if no core)
        fl_rda0  same with 0 for candidates without a flavonoid core
  E13 glycosylation site from the radical aglycone (negative mode): 3-O-glycosides of flavonols give a strong
      [Y0-H]*- radical ion, 7-O / 4'-O glycosides mostly the heterolytic Y0-. Aglycone = largest fragment after
      cutting every anomeric C - exocyclic O bond (the O stays on the aglycone).
        fl_glyc  log((I[Y0-H]* + .02) / (I[Y0-] + .02)) x (+1 if the sugar sits on O3 of a flavonol, else -1)
  E14 interglycosidic linkage: counted only (queries whose isomer list holds >= 2 flavonoid diglycosides);
      no signal is fitted when there are too few cases (reported in the log).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TOL_DA, TOL_PPM = 0.01, 15.0
H_ATOM, PROTON = 1.00782503207, 1.007276467
SM_FLAV2 = '[#8;R]1~[#6;R](-[#6;a])~[#6;R]~[#6;R](=[#8])~[#6;R]2~[#6;R]~[#6;R]~[#6;R]~[#6;R]~[#6;R]~2~1'
SM_FLAV3 = '[#8;R]1~[#6;R]~[#6;R](-[#6;a])~[#6;R](=[#8])~[#6;R]2~[#6;R]~[#6;R]~[#6;R]~[#6;R]~[#6;R]~2~1'
SM_ANOM = '[CX4;R](~[OX2;R])-[OX2;!R]'


def _is_pos(mode):
    """Polarity of the bench spectra: int 1 / -1 (also accepts '+', 'pos', 'positive')."""
    if isinstance(mode, str):
        return mode.strip().lower().startswith(('+', 'p', '1'))
    return float(mode) > 0


def _int_at(mz, it, target):
    tol = max(TOL_DA, target * TOL_PPM * 1e-6)
    m = np.abs(mz - target) <= tol
    return float(it[m].max()) if m.any() else 0.0


def _capped_masses(mol, bonds):
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    fm = Chem.FragmentOnBonds(mol, bonds, addDummies=True)
    frags = Chem.GetMolFrags(fm, asMols=True, sanitizeFrags=False)
    idx = Chem.GetMolFrags(fm, asMols=False, sanitizeFrags=False)
    out = []
    for f, ii in zip(frags, idx):
        nd = sum(1 for a in f.GetAtoms() if a.GetAtomicNum() == 0)
        try:
            f.UpdatePropertyCache(strict=False)
            w = ExactMolWt(f) + nd * H_ATOM
        except Exception:  # noqa: BLE001
            w = np.nan
        out.append((set(ii), w))
    return out


def candidate_rules(smiles):
    """Per SMILES: dict(rda_pos=[...], rda_neg=[...], agly=mass or nan, is3o=bool, n_sug=int, flav=bool)."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    p2, p3, pa = Chem.MolFromSmarts(SM_FLAV2), Chem.MolFromSmarts(SM_FLAV3), Chem.MolFromSmarts(SM_ANOM)
    res = []
    for s in smiles:
        d = dict(flav=False, rda_pos=[], rda_neg=[], agly=np.nan, is3o=False, n_sug=0)
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            res.append(d); continue
        match, kind = None, None
        mm = m.GetSubstructMatches(p2)
        if mm:
            match, kind = mm[0], 2
        else:
            mm = m.GetSubstructMatches(p3)
            if mm:
                match, kind = mm[0], 3
        anom = m.GetSubstructMatches(pa)
        d['n_sug'] = len(anom)
        if match is not None:
            d['flav'] = True
            o1, c2 = match[0], match[1]
            c3 = match[3] if kind == 2 else match[2]
            c4 = match[4]
            b1 = m.GetBondBetweenAtoms(o1, c2); b2 = m.GetBondBetweenAtoms(c3, c4)
            if b1 is not None and b2 is not None:
                try:
                    for atoms, w in _capped_masses(m, [b1.GetIdx(), b2.GetIdx()]):
                        if np.isfinite(w) and w > 40:
                            d['rda_pos'].append(w - 2 * H_ATOM + PROTON)
                            d['rda_neg'].append(w - 2 * H_ATOM - PROTON)
                except Exception:  # noqa: BLE001
                    pass
            if anom:
                bonds = []
                for ca, _ro, oe in anom:
                    b = m.GetBondBetweenAtoms(ca, oe)
                    if b is not None:
                        bonds.append(b.GetIdx())
                    if kind == 2 and any(nb.GetIdx() == c3 for nb in m.GetAtomWithIdx(oe).GetNeighbors()):
                        d['is3o'] = True
                if bonds:
                    try:
                        parts = _capped_masses(m, sorted(set(bonds)))
                        core = [w for atoms, w in parts if c4 in atoms]
                        if core:
                            # cut bonds leave the exocyclic O on the aglycone side: capped mass already has O-H
                            d['agly'] = core[0]
                    except Exception:  # noqa: BLE001
                        pass
        res.append(d)
    return res


def compute(c_sig: pd.DataFrame, spectra: pd.DataFrame, iso_rows: np.ndarray) -> pd.DataFrame:
    uniq = pd.unique(c_sig.smiles.values)
    rules = dict(zip(uniq, candidate_rules(uniq)))
    spec_by_q = {k: v for k, v in spectra.groupby('qid')}
    out = np.full((len(c_sig), 3), np.nan)
    pos = pd.Series(np.arange(len(c_sig)), index=c_sig.index)
    for qid, g in c_sig.groupby('qid', sort=False):
        sp = spec_by_q.get(qid)
        if sp is None:
            continue
        specs = []
        for mz, it, mode in zip(sp.mz, sp.it, sp['mode']):
            mz = np.asarray(mz, float); it = np.asarray(it, float)
            if len(mz):
                specs.append((mz, it / max(it.max(), 1e-12), _is_pos(mode)))
        for r, smi in zip(pos.reindex(g.index).values, g.smiles.values):
            d = rules[smi]
            if not d['flav']:
                out[r, 1] = 0.0
                continue
            best = 0.0
            for mz, it, pos_mode in specs:
                ions = d['rda_pos'] if pos_mode else d['rda_neg']
                best = max(best, sum(_int_at(mz, it, x) for x in ions))
            out[r, 0] = best; out[r, 1] = best
            if np.isfinite(d['agly']) and d['n_sug'] > 0:
                vals = []
                for mz, it, pos_mode in specs:
                    if pos_mode:
                        continue
                    y0 = d['agly'] - PROTON
                    vals.append(np.log((_int_at(mz, it, y0 - H_ATOM) + 0.02) / (_int_at(mz, it, y0) + 0.02)))
                if vals:
                    out[r, 2] = float(np.mean(vals)) * (1.0 if d['is3o'] else -1.0)
    res = pd.DataFrame(out, index=c_sig.index, columns=['fl_rda', 'fl_rda0', 'fl_glyc'])
    # E14 applicability count: ISO lists with >= 2 flavonoid diglycoside isomers
    di = np.array([rules[s]['flav'] and rules[s]['n_sug'] >= 2 for s in c_sig.smiles.values])
    n14 = int((pd.Series(di & iso_rows).groupby(c_sig.qid.values).sum() >= 2).sum())
    nfl = int((pd.Series(np.isfinite(out[:, 0]) & iso_rows).groupby(c_sig.qid.values).sum() >= 2).sum())
    ngl = int((pd.Series(np.isfinite(out[:, 2]) & iso_rows).groupby(c_sig.qid.values).sum() >= 2).sum())
    print(f'  flav rules: ISO queries with >=2 flavonoid isomers {nfl}, with >=2 flavonoid O-glycosides {ngl}, '
          f'with >=2 flavonoid diglycosides (E14) {n14}', flush=True)
    return res
