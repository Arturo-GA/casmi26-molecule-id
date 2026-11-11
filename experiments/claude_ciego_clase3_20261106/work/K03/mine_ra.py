# Mine train identities for reductive-amination-type secondary amines; derive amine and carbonyl building blocks.
import sys, json, collections, numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
T = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
OUT = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K03")
ids = pd.read_parquet(T / 'identities.parquet')
patt = Chem.MolFromSmarts('[CX4;!$(C[N,O,S]~[!#6;!#1]);!$(C=*)][NX3H1;!$(N-[C,S,P]=[O,S,N]);!$(N-a)][CX4;!$(C=*)]')
amines = collections.Counter(); carbs = collections.Counter(); ex = {}
n = 0
for smi in ids.smiles:
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumAtoms() > 70: continue
    hits = m.GetSubstructMatches(patt)
    if not hits: continue
    n += 1
    for c1, nn, c2 in hits:
        for ca, cb in ((c1, c2), (c2, c1)):
            # amine keeps N bonded to ca; carbonyl from cb side
            rw = Chem.RWMol(m)
            rw.RemoveBond(nn, cb)
            # carbonyl: add =O on cb (cb must have >=1 H)
            atom_cb = rw.GetAtomWithIdx(cb)
            if atom_cb.GetTotalNumHs() < 1: continue
            o = rw.AddAtom(Chem.Atom(8))
            rw.AddBond(cb, o, Chem.BondType.DOUBLE)
            for a in (cb, nn):
                rw.GetAtomWithIdx(a).SetNoImplicit(False); rw.GetAtomWithIdx(a).SetNumExplicitHs(0)
            try:
                mm = rw.GetMol(); Chem.SanitizeMol(mm)
            except Exception:
                continue
            frags = Chem.GetMolFrags(mm, asMols=True, sanitizeFrags=True)
            if len(frags) != 2: continue
            am = [f for f in frags if f.HasSubstructMatch(Chem.MolFromSmarts('[NX3;H2]'))]
            cf = [f for f in frags if f.HasSubstructMatch(Chem.MolFromSmarts('[CX3]=O'))]
            if not am or not cf: continue
            a_s = Chem.MolToSmiles(am[0]); c_s = Chem.MolToSmiles([f for f in frags if f is not am[0]][0])
            amines[a_s] += 1; carbs[c_s] += 1
            ex.setdefault((a_s, c_s), smi)
print('molecules with sec-amine', n, 'amines', len(amines), 'carbonyls', len(carbs))
json.dump({'amines': amines.most_common(), 'carbs': carbs.most_common(), 'pairs': [[k[0], k[1], v] for k, v in ex.items()]}, open(OUT / 'ra_blocks.json', 'w'))
for s, c in amines.most_common(60): print('A', c, s)
for s, c in carbs.most_common(60): print('C', c, s)
