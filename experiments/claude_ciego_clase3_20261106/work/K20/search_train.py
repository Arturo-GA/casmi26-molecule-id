import sys, pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
d = pd.read_parquet(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index/identities.parquet')
pats = {
 'BA_amide': Chem.MolFromSmarts('C1CCC2C(C1)CCC1C2CCC2CCC(C(C)CCC(=O)[NX3])C12'),
 'BA_any': Chem.MolFromSmarts('C1CCC2C(C1)CCC1C2CCC2CCC(C(C)CCC(=O))C12'),
 'DMAPA_amide': Chem.MolFromSmarts('C(=O)NCCCN(C)C'),
 'NCH2CH2CONH2': Chem.MolFromSmarts('[NX3,NX4+]CCC(=O)[NH2]'),
 'sulfate': Chem.MolFromSmarts('COS(=O)(=O)[OH,O-]'),
}
# quick prefilter on formula: contains N
hits = {k: [] for k in pats}
for i, (s, f, m) in enumerate(zip(d.smiles, d.formula, d.mono_mass)):
    if 'N' not in f and 'S' not in f:
        continue
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        continue
    for k, p in pats.items():
        if k == 'BA_any':
            continue
        if mol.HasSubstructMatch(p):
            hits[k].append((round(m, 4), f, s))
for k, v in hits.items():
    print('==', k, len(v))
    for x in sorted(v)[:400]:
        if k in ('BA_amide',) or (k != 'sulfate' and len(v) < 400):
            print('  ', x)
