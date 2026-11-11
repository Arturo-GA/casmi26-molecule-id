import csv
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
W='C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K18/'
pats={'pent4ynoyl':'[CH]#C[CH2][CH2]C(=O)[NX3]','pentadienoyl':'[CH2]=[CH][CH]=[CH]C(=O)[NX3]',
'IleOEt_anyacyl':'[CH3][CH2]OC(=O)[CH](N)[CH]([CH3])[CH2][CH3]','LeuOEt_any':'[CH3][CH2]OC(=O)[CH](N)[CH2][CH]([CH3])[CH3]',
'C5H5O_acyl_any':'[#6]C(=O)[NX3]'}
P={k:Chem.MolFromSmarts(v) for k,v in pats.items()}
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
for k in ['pent4ynoyl','pentadienoyl','IleOEt_anyacyl','LeuOEt_any']:
    print('==',k)
    with open(W+'train_window.csv',newline='',encoding='utf-8') as fh:
        for row in csv.DictReader(fh):
            m=Chem.MolFromSmiles(row['smiles'])
            if m is not None and m.HasSubstructMatch(P[k]):
                print('  ',row['formula'],row['source'],row['key'],row['smiles'])
