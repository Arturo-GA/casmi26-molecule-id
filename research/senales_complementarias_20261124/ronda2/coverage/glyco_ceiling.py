"""Glycoside-assembly ceiling on the organizer's 250 NP examples (read-only, CPU, one thread).

For each molecule: find sugar rings (5/6-membered, one ring O, all-sp3, >=2 ring C with exocyclic O), cleave every
glycosidic bond (anomeric C - exocyclic O, or anomeric C - aromatic C for C-glycosides), cap with H, and keep the
non-sugar fragment as the aglycone. Then measure:
  - aglycone presence in the public pool (train + COCONUT, pool_popularity.csv) and in the PubChem tier (pc_ik14.npy)
  - spectral evidence: protonated / deprotonated aglycone ion (Y0) and sugar neutral losses from the precursor
  - enumeration ceiling: re-attach the cleaved sugar unit(s) at every OH of the aglycone (O-glycosides; chains for
    disaccharides) and check whether the true InChIKey first block is in the enumerated set; set size
  - polarity mix (positive-only molecules are the ones that can fall in the 0.509 base's weak group)
"""
import sys
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')
ROOT = r"C:/Kaggle/CASMI 2026/"
SRC = ROOT + "data/train.parquet"
cols = ['inchikey14', 'normalized_smiles', 'ionization_mode', 'adduct', 'precursor_mz', 'ms2_mzs',
        'ms2_normalized_intensities']
t = pq.read_table(SRC, columns=cols, filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
mols = t.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles']].reset_index(drop=True)
print('molecules', len(mols), 'spectra', len(t))

PROTON = 1.007276
# cleaved at the anomeric C and capped with H: the glycosidic O stays on the aglycone, so each unit is the
# 1,5-anhydro form (free sugar minus one O)
SUGAR_FORMULA = {'C6H12O5': 'hex', 'C6H12O4': 'dhex', 'C5H10O4': 'pent', 'C6H10O6': 'uronic'}
SUGAR_LOSS = {'hex': 162.05282, 'dhex': 146.05791, 'pent': 132.04226, 'uronic': 176.03209}
SUGAR_SMI = {'hex': 'C1OC(CO)C(O)C(O)C1O', 'dhex': 'C1OC(C)C(O)C(O)C1O', 'pent': 'C1OCC(O)C(O)C1O',
             'uronic': 'C1OC(C(=O)O)C(O)C(O)C1O'}


def sugar_rings(m):
    out = []
    ri = m.GetRingInfo()
    for ring in ri.AtomRings():
        if len(ring) not in (5, 6):
            continue
        atoms = [m.GetAtomWithIdx(i) for i in ring]
        if sum(a.GetSymbol() == 'O' for a in atoms) != 1:
            continue
        if any(a.GetIsAromatic() for a in atoms):
            continue
        if any(a.GetSymbol() not in ('C', 'O') for a in atoms):
            continue
        rs = set(ring)
        bad = False
        for i in ring:
            for j in ring:
                if i < j:
                    b = m.GetBondBetweenAtoms(i, j)
                    if b is not None and b.GetBondTypeAsDouble() != 1.0:
                        bad = True
        if bad:
            continue
        nO = 0
        for a in atoms:
            if a.GetSymbol() != 'C':
                continue
            for nb in a.GetNeighbors():
                if nb.GetIdx() not in rs and nb.GetSymbol() == 'O':
                    b = m.GetBondBetweenAtoms(a.GetIdx(), nb.GetIdx())
                    if b.GetBondTypeAsDouble() == 1.0:
                        nO += 1
        if nO < 2:
            continue
        ringO = [a.GetIdx() for a in atoms if a.GetSymbol() == 'O'][0]
        anomeric = []
        for nb in m.GetAtomWithIdx(ringO).GetNeighbors():
            if nb.GetIdx() not in rs:
                continue
            for x in nb.GetNeighbors():
                if x.GetIdx() in rs:
                    continue
                b = m.GetBondBetweenAtoms(nb.GetIdx(), x.GetIdx())
                if x.GetSymbol() == 'O' and b.GetBondTypeAsDouble() == 1.0:
                    # exocyclic O: glycosidic if that O has another heavy neighbour (not a free OH)
                    if x.GetDegree() >= 2:
                        anomeric.append((nb.GetIdx(), x.GetIdx(), 'O'))
                elif x.GetSymbol() == 'C' and x.GetIsAromatic():
                    anomeric.append((nb.GetIdx(), x.GetIdx(), 'C'))
        out.append((rs, anomeric))
    return out


def cleave(m):
    rings = sugar_rings(m)
    if not rings:
        return None
    sugar_atoms = set().union(*[r for r, _ in rings])
    bonds, kinds = [], []
    for rs, an in rings:
        for c, x, kind in an:
            bonds.append(m.GetBondBetweenAtoms(c, x).GetIdx())
            kinds.append(kind)
    if not bonds:
        return {'n_sugar_rings': len(rings), 'linked': 0}
    fm = Chem.FragmentOnBonds(m, bonds, addDummies=True)
    rw = Chem.RWMol(fm)
    for a in rw.GetAtoms():
        if a.GetAtomicNum() == 0:
            a.SetAtomicNum(1)
            a.SetIsotope(0)
    try:
        m2 = Chem.RemoveHs(rw.GetMol())
        Chem.SanitizeMol(m2)
    except Exception:
        return {'n_sugar_rings': len(rings), 'linked': len(bonds), 'err': True}
    mapping = []
    frags = Chem.GetMolFrags(m2, asMols=True, sanitizeFrags=True, fragsMolAtomMapping=mapping)
    agly, sugars = None, []
    for f, idx in zip(frags, mapping):
        idx = set(idx)
        if idx & sugar_atoms:
            sugars.append(rdMolDescriptors.CalcMolFormula(f))
        else:
            if agly is None or f.GetNumHeavyAtoms() > agly.GetNumHeavyAtoms():
                agly = f
    return {'n_sugar_rings': len(rings), 'linked': len(bonds), 'kinds': kinds, 'agly': agly, 'sugars': sugars}


def ik14(m):
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def attach(m, sugar):
    """all products of O-glycosylation at every OH of m with one sugar unit (ik14 -> mol)"""
    patt = Chem.MolFromSmarts('[OX2H1]')
    sug = Chem.MolFromSmiles(SUGAR_SMI[sugar])
    out = {}
    for (o,) in m.GetSubstructMatches(patt):
        rw = Chem.RWMol(Chem.CombineMols(m, sug))
        off = m.GetNumAtoms()
        rw.AddBond(o, off + 0, Chem.BondType.SINGLE)  # sugar atom 0 = anomeric C
        try:
            p = rw.GetMol()
            Chem.SanitizeMol(p)
            k = ik14(p)
            if k:
                out.setdefault(k, p)
        except Exception:
            pass
    return out


def attach_c(m, sugar):
    patt = Chem.MolFromSmarts('[cH1]')
    sug = Chem.MolFromSmiles(SUGAR_SMI[sugar])
    out = {}
    for (c,) in m.GetSubstructMatches(patt):
        rw = Chem.RWMol(Chem.CombineMols(m, sug))
        off = m.GetNumAtoms()
        rw.AddBond(c, off + 0, Chem.BondType.SINGLE)
        try:
            p = rw.GetMol()
            Chem.SanitizeMol(p)
            k = ik14(p)
            if k:
                out.setdefault(k, p)
        except Exception:
            pass
    return out


# ---------- membership sets ----------
pool = pd.read_csv(ROOT + "research/external/pubchem_popularity_prior/pool_popularity.csv", usecols=['inchikey14', 'formula', 'np_coconut'])
pool_keys = set(pool.inchikey14.astype(str))
pc = np.load(ROOT + "research/external/pubchem_popularity_prior/pc_ik14.npy", mmap_mode='r')
pc8 = np.ascontiguousarray(np.frombuffer(pc, dtype=np.uint8).reshape(-1, 14)[:, :8]).view('<u8').ravel()
pc8.sort()


def in_pc(keys):
    q = np.array([np.frombuffer(k.encode().ljust(14, b'\0')[:8], dtype='<u8')[0] for k in keys], dtype='<u8')
    pos = np.searchsorted(pc8, q)
    pos = np.clip(pos, 0, len(pc8) - 1)
    return pc8[pos] == q


# ---------- spectra per molecule ----------
spec = {}
for k, g in t.groupby('inchikey14'):
    spec[k] = [(r.ionization_mode, r.adduct, float(r.precursor_mz), np.asarray(r.ms2_mzs, float)) for r in g.itertuples()]


def has_peak(mz, target, tol=0.005):
    return len(mz) > 0 and np.min(np.abs(mz - target)) <= tol


rows = []
for r in mols.itertuples():
    m = Chem.MolFromSmiles(r.normalized_smiles)
    pols = {s[0] for s in spec[r.inchikey14]}
    polmix = 'pos_only' if pols == {'positive'} else ('neg_only' if pols == {'negative'} else 'both')
    res = cleave(m) if m is not None else None
    row = {'ik14': r.inchikey14, 'heavy': m.GetNumHeavyAtoms() if m else None, 'polmix': polmix,
           'glyco': False}
    if res and res.get('linked', 0) > 0 and res.get('agly') is not None:
        ag = res['agly']
        stypes = [SUGAR_FORMULA.get(f, 'other') for f in res['sugars']]
        row.update({'glyco': True, 'n_sugar': len(res['sugars']), 'sugar_types': '+'.join(sorted(stypes)),
                    'kinds': '+'.join(sorted(set(res['kinds']))), 'agly_ik14': ik14(ag),
                    'agly_heavy': ag.GetNumHeavyAtoms(), 'agly_mass': Descriptors.ExactMolWt(ag)})
        # spectral evidence
        y0p = y0n = loss_any = False
        losses = set()
        for pol, add, prec, mz in spec[r.inchikey14]:
            if pol == 'positive':
                if has_peak(mz, row['agly_mass'] + PROTON):
                    y0p = True
            else:
                if has_peak(mz, row['agly_mass'] - PROTON) or has_peak(mz, row['agly_mass'] - 2 * PROTON):
                    y0n = True
            for st, dm in SUGAR_LOSS.items():
                if has_peak(mz, prec - dm):
                    losses.add(st)
        row.update({'y0_pos': y0p, 'y0_neg': y0n, 'y0_any': y0p or y0n, 'loss_types': '+'.join(sorted(losses)),
                    'loss_matches_true': bool(set(stypes) & losses)})
        # enumeration ceiling
        cand = {}
        if all(s != 'other' for s in stypes) and len(stypes) == 1:
            if 'C' in res['kinds']:
                cand = attach_c(ag, stypes[0])
            else:
                cand = attach(ag, stypes[0])
        elif all(s != 'other' for s in stypes) and len(stypes) == 2 and 'C' not in res['kinds']:
            for a_, b_ in ((stypes[0], stypes[1]), (stypes[1], stypes[0])):
                first = attach(ag, a_)
                for k1, p1 in first.items():
                    cand.update(attach(p1, b_))  # chain on sugar OH or a second aglycone OH
        row.update({'enum_n': len(cand), 'enum_hit': r.inchikey14 in cand if cand else False})
    rows.append(row)

df = pd.DataFrame(rows)
g = df[df.glyco].copy()
g['agly_in_pool'] = g.agly_ik14.isin(pool_keys)
g['agly_in_pc'] = in_pc(list(g.agly_ik14.fillna('XXXXXXXXXXXXXX'))) if len(g) else []
g['agly_in_any'] = g.agly_in_pool | g.agly_in_pc

print('\n== polarity mix, all 250 ==')
print(df.polmix.value_counts().to_dict())
print('\n== glycosides ==')
print('glycosides detected:', len(g), f'({len(g) / len(df):.1%}); median heavy atoms {g.heavy.median():.0f} vs all {df.heavy.median():.0f}')
print('polarity mix of glycosides:', g.polmix.value_counts().to_dict())
print('sugar count:', g.n_sugar.value_counts().sort_index().to_dict())
print('sugar types:', g.sugar_types.value_counts().head(12).to_dict())
print('linkage kinds:', g.kinds.value_counts().to_dict())
print('aglycone in pool / in PubChem / in either:', int(g.agly_in_pool.sum()), int(g.agly_in_pc.sum()), int(g.agly_in_any.sum()))
print('Y0 aglycone ion seen: pos', int(g.y0_pos.sum()), 'neg', int(g.y0_neg.sum()), 'any', int(g.y0_any.sum()))
print('a true-sugar neutral loss seen from the precursor:', int(g.loss_matches_true.sum()))
std = g[g.sugar_types.str.split('+').apply(lambda s: all(x != 'other' for x in s))]
print('glycosides whose sugars are all standard (hex/dhex/pent/uronic):', len(std))
e = g[g.enum_n > 0]
print('enumerated (1-2 standard sugars):', len(e), '| true structure inside the enumerated set:', int(e.enum_hit.sum()))
if len(e):
    print('  enumerated set size: median', float(e.enum_n.median()), 'p75', float(e.enum_n.quantile(.75)), 'max', int(e.enum_n.max()))
    hit = e[e.enum_hit]
    print('  set size where hit: ', sorted(hit.enum_n.tolist()))
    print('  random-pick precision among hits (mean 1/size):', round(float((1 / hit.enum_n).mean()), 3) if len(hit) else None)
full = e[e.enum_hit & e.agly_in_any & e.y0_any]
print('chain complete (aglycone in pool or PubChem, Y0 seen, true structure enumerated):', len(full),
      '| of these positive-only:', int((full.polmix == 'pos_only').sum()))
print('positive-only glycosides with chain complete via a positive Y0:', int((e.enum_hit & e.agly_in_any & e.y0_pos & (e.polmix == 'pos_only')).sum()))
out = sys.argv[1] if len(sys.argv) > 1 else None
if out:
    df.merge(g[['ik14', 'agly_in_pool', 'agly_in_pc', 'agly_in_any']], on='ik14', how='left').to_csv(out, index=False)
    print('wrote', out)
