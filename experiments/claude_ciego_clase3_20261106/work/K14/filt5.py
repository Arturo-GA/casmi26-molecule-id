import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
df = pd.read_csv('pubchem_all.csv')
pats = {
 'X_CHMe_COOEt': '[#7,#8][CH1]([CH3])C(=O)O[CH2][CH3]',
 'X_CH2_COOEt': '[#7][CH2]C(=O)O[CH2][CH3]',
 'arom_CHMe_COOEt': 'a[CH1]([CH3])C(=O)O[CH2][CH3]',
}
P = {k: Chem.MolFromSmarts(v) for k,v in pats.items()}
for k,p in P.items():
    print('=====',k)
    for r in df.itertuples():
        s=r.ConnectivitySMILES
        if '.' in s or '+' in s: continue
        m=Chem.MolFromSmiles(s)
        if m is None: continue
        if m.HasSubstructMatch(p):
            print(r.CID, r.pop, s)
