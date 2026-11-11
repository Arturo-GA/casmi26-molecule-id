# Enumera los isomeros posicionales cloro-dimetoxi-bencilidenaminoguanidina (C10H13ClN4O2)
import itertools, sys
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

out = {}
# posiciones del anillo: 1 = C(ipso) que lleva CH=N-NH-C(=NH)NH2 ; 2..6
for cl in range(2, 7):
    rest = [p for p in range(2, 7) if p != cl]
    for ome in itertools.combinations(rest, 2):
        subs = {p: '[H]' for p in range(2, 7)}
        subs[cl] = 'Cl'
        for p in ome:
            subs[p] = 'OC'
        # construir SMILES: c1(C=NNC(=N)N)c(s2)c(s3)c(s4)c(s5)c1(s6)
        def s(p):
            return '' if subs[p] == '[H]' else '(' + subs[p] + ')'
        smi = 'NC(=N)NN=Cc1c%sc%sc%sc%sc1%s' % (s(2), s(3), s(4), s(5), s(6))
        smi = smi.replace('c()', 'c')
        m = Chem.MolFromSmiles(smi)
        can = Chem.MolToSmiles(m)
        key = Chem.MolToInchiKey(m)[:14]
        mirror_label = (cl, tuple(sorted(ome)))
        if key not in out:
            out[key] = (cl, ome, can, CalcMolFormula(m))
for k, (cl, ome, can, f) in sorted(out.items(), key=lambda x: (x[1][0], x[1][1])):
    print(k, 'Cl%d' % cl, 'OMe%s' % ','.join(map(str, ome)), f, can)
print(len(out), 'isomeros unicos')
