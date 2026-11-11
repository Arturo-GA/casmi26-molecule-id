import sys
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
T = r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index"
ids = pd.read_parquet(T + "/identities.parquet")
pats = {
 'MeO_indol3ylCH2C': Chem.MolFromSmarts('[CH3]Oc1ccc2[nH]cc([CH2][CX4,CX3])c2c1'),
}
for i, r in ids.iterrows():
    if r.formula not in ('C11H11NO3','C12H14N2O3','C13H16N2O3','C11H12N2O3','C12H13NO3','C13H16N2O2'): continue
    m = Chem.MolFromSmiles(r.smiles)
    if m is None: continue
    for k, p in pats.items():
        if m.HasSubstructMatch(p):
            print(k, i, r.inchikey14, r.formula, r.smiles)
