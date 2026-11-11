# Enumerate Diels-Alder and [2+2] heterodimers of N-acyl tryptamines (A: C16H18N2O dienamides; B: C15H18N2O enamides)
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
T = 'NCCc1c[nH]c2ccccc12'
A = {  # dienoyl acyls (diene), written as acid part attached to C(=O)T
 'sorboyl': 'CC=CC=CC(=O)'+T,
 '4Me-pentadienoyl': 'C=C(C)C=CC(=O)'+T,
 '3Me-pentadienoyl': 'C=CC(C)=CC(=O)'+T,
 '2Me-pentadienoyl': 'C=CC=C(C)C(=O)'+T,
 'hexa-3,5-dienoyl': 'C=CC=CCC(=O)'+T,
}
B = {
 'senecioyl': 'CC(C)=CC(=O)'+T,
 'tigloyl': 'CC=C(C)C(=O)'+T,
 'pent-2-enoyl': 'CCC=CC(=O)'+T,
 '2-methylenebutanoyl': 'C=C(CC)C(=O)'+T,
 'pent-4-enoyl': 'C=CCCC(=O)'+T,
 'pent-3-enoyl': 'CC=CCC(=O)'+T,
 '3Me-but-3-enoyl': 'C=C(C)CC(=O)'+T,
 '2Me-but-3-enoyl': 'C=CC(C)C(=O)'+T,
}
da = AllChem.ReactionFromSmarts('[C:1]=[C:2][C:3]=[C:4].[C:5]=[C:6]>>[C:1]1[C:2]=[C:3][C:4][C:5][C:6]1')
cb = AllChem.ReactionFromSmarts('[C:1]=[C:2].[C:5]=[C:6]>>[C:1]1[C:2][C:5][C:6]1')
seen = {}
def key(m):
    return Chem.MolToInchiKey(m)[:14]
out = []
for an, asmi in A.items():
    am = Chem.MolFromSmiles(asmi)
    for bn, bsmi in B.items():
        bm = Chem.MolFromSmiles(bsmi)
        for rxn, rn in ((da, 'DA'), (cb, '22')):
            for prods in rxn.RunReactants((am, bm)):
                p = prods[0]
                try:
                    Chem.SanitizeMol(p)
                except Exception:
                    continue
                smi = Chem.MolToSmiles(p)
                m = Chem.MolFromSmiles(smi)
                if m is None: continue
                if rdMolDescriptors.CalcMolFormula(m) != 'C31H36N4O2': continue
                # exclude reactions that used aromatic/indole atoms (pattern C= matches only aliphatic C by default)
                k = key(m)
                if k in seen: continue
                seen[k] = (rn, an, bn, smi)
                out.append((rn, an, bn, k, smi))
print(len(out))
with open('gen_all.tsv', 'w') as f:
    for o in out:
        f.write('\t'.join(o) + '\n')
for o in out[:400]:
    print(*o)
