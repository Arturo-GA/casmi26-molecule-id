import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
from pathlib import Path
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
ids = pd.read_parquet(D/'identities.parquet')
steroid = Chem.MolFromSmarts('C1CCC2C(C1)CCC1C2CCC2CCCC12')
pats = {
 'ring-O-aminoacyl': Chem.MolFromSmarts('[C;R]OC(=O)[CX4;!R][NX3;!$(NC=O)]'),
 'ring-O-acyl(any)': Chem.MolFromSmarts('[C;R;$(C1CCC2CCCCC2C1),$(C1CC2CCCCC2CC1)]OC(=O)[#6]'),
 'ring-NH-acyl': Chem.MolFromSmarts('[C;R][NX3;H1]C(=O)[#6]'),
}
for name, p in pats.items():
    hits = []
    for i, r in ids.iterrows():
        s = r.smiles
        if len(s) > 220: continue
        if name != 'ring-O-acyl(any)' and 'N' not in s: continue
        m = Chem.MolFromSmiles(s)
        if m is None or not m.HasSubstructMatch(steroid): continue
        if m.HasSubstructMatch(p):
            hits.append((r.formula, s))
    print('==', name, len(hits))
    for f, s in hits[:25]:
        print('  ', f, s)
