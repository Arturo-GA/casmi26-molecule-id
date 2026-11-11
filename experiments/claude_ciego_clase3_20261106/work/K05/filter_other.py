"""Other C5H10N+ (m/z 84) donors among PubChem C13H19N: 1-methylpyrrolidin-2-yl, 2-methylpyrrolidin-2-yl, 3-(arylmethyl)pyrrolidine, etc."""
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
df = pd.read_csv(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K05/pubchem_C13H19N_all.csv')
P = {
 'NMe-pyrrolidin-2-yl': '[CH3][NX3]1[CH1]([#6])[CH2][CH2][CH2]1',
 '2-Me-pyrrolidin-2-yl': '[NX3;H1]1[CX4]([CH3])([#6])[CH2][CH2][CH2]1',
 'pyrrolidin-3-ylmethyl-aryl': '[NX3;H1]1[CH2][CH1]([CH2]c)[CH2][CH2]1',
 'pyrrolidin-2-ylmethyl-aryl': '[NX3;H1]1[CH1]([CH2]c)[CH2][CH2][CH2]1',
 '3-Me-pyrrolidin-3-yl-aryl': '[NX3;H1]1[CH2][CX4]([CH3])(c)[CH2][CH2]1',
 'azepan-?': '[NX3;H1]1[CX4][CX4][CX4][CX4][CX4][CX4]1',
 'N-ethylpyrrolidin-?': '[CH3][CH2][NX3]1[CX4][CX4][CX4][CX4]1',
}
pats = {k: Chem.MolFromSmarts(v) for k, v in P.items()}
rows = []
for r in df.itertuples():
    m = Chem.MolFromSmiles(r.ConnectivitySMILES)
    if m is None: continue
    for k, p in pats.items():
        if m.HasSubstructMatch(p):
            rows.append((k, r.pop, r.CID, str(r.Title)[:45], r.ConnectivitySMILES))
o = pd.DataFrame(rows, columns=['cls', 'pop', 'cid', 'title', 'smi']).sort_values(['cls', 'pop'], ascending=[True, False])
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 400); pd.set_option('display.max_colwidth', 70)
print(o.groupby('cls').size())
print(o.groupby('cls').head(15).to_string(index=False))
