import csv, sys
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
from collections import Counter
fn = sys.argv[1]
rows = list(csv.DictReader(open(fn, encoding='utf-8')))
def counts(m, atoms):
    c = Counter()
    for i in atoms:
        a = m.GetAtomWithIdx(i)
        c[a.GetSymbol()] += 1
        c['H'] += a.GetTotalNumHs()
    return c
res = []
for r in rows:
    m = Chem.MolFromSmiles(r['SMILES'])
    if m is None or len(Chem.GetMolFrags(m)) > 1: continue
    hits = []
    # single bond cuts (acyclic)
    for b in m.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE: continue
        em = Chem.RWMol(m)
        em.RemoveBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        frags = Chem.GetMolFrags(em, asMols=False)
        if len(frags) != 2: continue
        # add back implicit H counts: removing bond in RWMol does not adjust Hs; compute H from original minus nothing
        c1 = counts(m, frags[0]); c2 = counts(m, frags[1])
        for ca, cb in ((c1, c2), (c2, c1)):
            if ca['C'] == 16 and ca['N'] == 2 and ca['O'] == 1 and cb['C'] == 15 and cb['N'] == 2 and cb['O'] == 1:
                hits.append(('1cut', ca['H'], cb['H']))
    # two-bond ring cuts (for cycloreversion): bonds in same ring
    ri = m.GetRingInfo()
    for ring in ri.BondRings():
        if len(ring) not in (4, 5, 6): continue
        for i in range(len(ring)):
            for j in range(i+1, len(ring)):
                b1 = m.GetBondWithIdx(ring[i]); b2 = m.GetBondWithIdx(ring[j])
                if b1.GetBondType() != Chem.BondType.SINGLE or b2.GetBondType() != Chem.BondType.SINGLE: continue
                em = Chem.RWMol(m)
                em.RemoveBond(b1.GetBeginAtomIdx(), b1.GetEndAtomIdx())
                em.RemoveBond(b2.GetBeginAtomIdx(), b2.GetEndAtomIdx())
                frags = Chem.GetMolFrags(em, asMols=False)
                if len(frags) != 2: continue
                c1 = counts(m, frags[0]); c2 = counts(m, frags[1])
                for ca, cb in ((c1, c2), (c2, c1)):
                    if ca['C'] == 16 and ca['N'] == 2 and ca['O'] == 1 and cb['C'] == 15 and cb['N'] == 2 and cb['O'] == 1:
                        hits.append(('2cut', ca['H'], cb['H']))
    if hits:
        res.append((r['CID'], r['PatentCount'], r['LiteratureCount'], float(r['frag']), sorted(set(hits)), r['SMILES'], r['Title'][:60]))
res.sort(key=lambda x: -x[3])
print(len(res), 'candidates with C16N2O/C15N2O split')
for x in res:
    print(*x)
