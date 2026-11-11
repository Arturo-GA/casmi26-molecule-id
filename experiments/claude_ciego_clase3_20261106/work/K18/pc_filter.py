import csv
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
W='C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K18/'
pats={
 'AA_OEt_C4side':'[CH3][CH2]OC(=O)[CX4]([NX3])[#6]',
 'ethyl_ester_any':'[CH3][CH2]OC(=O)[#6]',
 'N_acyl_any':'[#6]C(=O)[NX3;H1]',
}
P={k:Chem.MolFromSmarts(v) for k,v in pats.items()}
# immonium-compatible: alpha carbon bonded to N and ester, total C4H9 substituents -> check via fragment: amine part C8H17NO2
amine_core=Chem.MolFromSmarts('[CH3][CH2]OC(=O)[CX4;!R]([NX3;!R])')
n=0; hits=[]
with open(W+'pubchem_C13H21NO3_all.csv',newline='',encoding='utf-8') as fh:
    for row in csv.DictReader(fh):
        m=Chem.MolFromSmiles(row['SMILES'])
        if m is None: continue
        n+=1
        if m.HasSubstructMatch(amine_core):
            hits.append((row['CID'],row['PatentCount'],row['LiteratureCount'],row['SMILES'],row.get('Title','')[:50]))
print('parsed',n,'amino-ethyl-ester hits',len(hits))
for h in hits: print(*h)
