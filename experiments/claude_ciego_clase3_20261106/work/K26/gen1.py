"""Enumerate hypothesis structures for K26 (C14H29NO2) and write SMILES list."""
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

amines = {
    'iPr2N': 'N(C(C)C)C(C)C',
    'Pr2N': 'N(CCC)CCC',
    'iPrPrN': 'N(C(C)C)CCC',
}
c4 = {'nBu': 'CCCC', 'iBu': 'CC(C)C', 'sBu': 'C(C)CC', 'tBu': 'C(C)(C)C'}
c5 = {'nPent': 'CCCCC', '1MeBu': 'C(C)CCC', '1EtPr': 'C(CC)CC', '2MeBu': 'CC(C)CC',
      '3MeBu': 'CCC(C)C', 'tAm': 'C(C)(C)CC', '12diMePr': 'C(C)C(C)C', 'neoPent': 'CC(C)(C)C'}
out = []
# H1: beta-amino crotonate esters R2N-CH(CH3)-CH2-COO-R3
for an, a in amines.items():
    for rn, r in c4.items():
        out.append((f'H1_{an}_{rn}', f'CC(CC(=O)O{r}){a}'))
# H2: 2-(dialkylamino)ethyl esters of C6 acids R2N-CH2CH2-O-CO-C5H11
for an, a in amines.items():
    for rn, r in c5.items():
        out.append((f'H2_{an}_{rn}', f'C({a})COC(=O){r}'))
# H3: alanine-type esters R2N-CH(CH3)-COO-C5H11
for an, a in amines.items():
    for rn, r in c5.items():
        out.append((f'H3_{an}_{rn}', f'CC({a})C(=O)O{r}'))
# H4: N,O-acetal esters R2N-CH(CH3)-O-CO-C5H11
for an, a in amines.items():
    for rn, r in c5.items():
        out.append((f'H4_{an}_{rn}', f'CC({a})OC(=O){r}'))
# H5: 4-aminobutanoate C4 esters R2N-(CH2)3-COO-R3
for an, a in amines.items():
    for rn, r in c4.items():
        out.append((f'H5_{an}_{rn}', f'C({a})CCC(=O)O{r}'))
seen = set()
with open('cands1.tsv', 'w') as f:
    for name, smi in out:
        m = Chem.MolFromSmiles(smi)
        can = Chem.MolToSmiles(m)
        fm = CalcMolFormula(m)
        assert fm == 'C14H29NO2', (name, smi, fm)
        if can in seen:
            continue
        seen.add(can)
        f.write(f'{name}\t{can}\n')
print(len(seen))
