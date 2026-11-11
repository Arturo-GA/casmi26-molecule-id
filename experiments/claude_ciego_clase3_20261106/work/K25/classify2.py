import pandas as pd
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
out = pd.read_pickle('classified.pkl')
P = {
 'methylbenzylN': '[CH3]c1[cH][cH][cH][cH]c1[CH2][NX3;!$(N[CX3]=O)].[#6]',
 'methylbenzylN_any': '[CH3]c1ccccc1.[CH2;!R]([NX3])c',
 'xylyl/ethylphenyl-N lactam etc': '[NX3](c)[CH2]',
}
pm = Chem.MolFromSmarts('[CH3]c1aaaaa1')
cands = []
for r in out.itertuples():
    m = Chem.MolFromSmiles(r.smiles)
    # methylbenzyl attached to N via CH2 (any ring position)
    if m.HasSubstructMatch(Chem.MolFromSmarts('[CH3]c1ccc([CH2][NX3])cc1')) or m.HasSubstructMatch(Chem.MolFromSmarts('[CH3]c1cccc([CH2][NX3])c1')) or m.HasSubstructMatch(Chem.MolFromSmarts('[CH3]c1ccccc1[CH2][NX3]')):
        cands.append(r)
print('methylbenzyl-N:', len(cands))
for r in sorted(cands, key=lambda r: (-r.frag, -r.pop))[:45]:
    print(f'  CID {r.CID:<10} pop {r.pop:<4} frag {r.frag:.3f} {r.smiles:45s} {r.title}')
