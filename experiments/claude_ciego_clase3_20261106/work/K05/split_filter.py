"""Filtra candidatas C13H19N: una sola union aciclica que separe un fragmento C5N (con N)
de un fragmento C8 sin N (perdida neutra C8H10 -> ion C5H10N+ 84.081).
Clasifica el tipo de anillo/posicion del fragmento nitrogenado y del fragmento C8."""
import csv, sys, collections
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as D
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

src = sys.argv[1]
out = sys.argv[2]
rows = list(csv.DictReader(open(src, encoding='utf-8')))

def frag_formula(mol, atoms):
    c = collections.Counter(mol.GetAtomWithIdx(a).GetSymbol() for a in atoms)
    h = sum(mol.GetAtomWithIdx(a).GetTotalNumHs() for a in atoms)
    return c, h

res = []
for r in rows:
    smi = r['SMILES']
    m = Chem.MolFromSmiles(smi)
    if m is None:
        continue
    if '.' in smi:
        continue
    if m.GetNumAtoms() != 14:
        continue
    hits = []
    for b in m.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        a1, a2 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        em = Chem.RWMol(m)
        em.RemoveBond(a1, a2)
        frags = Chem.GetMolFrags(em, asMols=False, sanitizeFrags=False)
        if len(frags) != 2:
            continue
        for fa, fb in (frags, frags[::-1]):
            ca, ha = frag_formula(m, fa)
            cb, hb = frag_formula(m, fb)
            if ca.get('N', 0) == 1 and ca.get('C', 0) == 5 and cb.get('C', 0) == 8 and cb.get('N', 0) == 0:
                # tipo de union: atomo del lado N
                an = a1 if a1 in fa else a2
                ac = a2 if an == a1 else a1
                atN = m.GetAtomWithIdx(an)
                atC = m.GetAtomWithIdx(ac)
                # distancia del atomo de union al N
                nidx = [a for a in fa if m.GetAtomWithIdx(a).GetSymbol() == 'N'][0]
                dist = len(Chem.GetShortestPath(m, an, nidx)) - 1 if an != nidx else 0
                ringN = m.GetAtomWithIdx(nidx).IsInRing()
                ri = m.GetRingInfo()
                nring = [len(rr) for rr in ri.AtomRings() if nidx in rr]
                hits.append(dict(dist=dist, ringN=ringN, nringsize=(nring[0] if nring else 0),
                                 C8_aromatic=atC.GetIsAromatic(), C8_atom_degree=atC.GetDegree(),
                                 N_side_atom_arom=atN.GetIsAromatic()))
    if hits:
        res.append((r, hits))

with open(out, 'w', newline='', encoding='utf-8') as fh:
    w = csv.writer(fh)
    w.writerow(['CID', 'SMILES', 'Title', 'pat', 'lit', 'frag', 'key', 'dist', 'ringN', 'nringsize', 'C8_aromatic_at_bond', 'NH'])
    for r, hits in res:
        m = Chem.MolFromSmiles(r['SMILES'])
        nH = [a.GetTotalNumHs() for a in m.GetAtoms() if a.GetSymbol() == 'N'][0]
        for h in hits:
            w.writerow([r['CID'], r['SMILES'], r['Title'], r['PatentCount'], r['LiteratureCount'], r['frag'], r['key'],
                        h['dist'], h['ringN'], h['nringsize'], h['C8_aromatic'], nH])
print('candidatas con corte C5N|C8:', len(res), 'de', len(rows))
cnt = collections.Counter()
for r, hits in res:
    m = Chem.MolFromSmiles(r['SMILES'])
    nH = [a.GetTotalNumHs() for a in m.GetAtoms() if a.GetSymbol() == 'N'][0]
    for h in hits:
        cnt[(h['dist'], h['ringN'], h['nringsize'], h['C8_aromatic'], nH)] += 1
for k, v in sorted(cnt.items(), key=lambda x: -x[1]):
    print('dist=%d ringN=%s ring=%d C8arom_at_bond=%s NH=%d : %d' % (k + (v,)))
