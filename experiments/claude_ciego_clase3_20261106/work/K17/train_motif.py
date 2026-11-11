import sys, json
import numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
ids = pd.read_parquet(D / 'identities.parquet')
man = json.loads((D / 'manifest.json').read_text())
print(ids.columns.tolist(), len(ids))
patts = {k: Chem.MolFromSmarts(v) for k, v in {
    'guanylhydrazone': '[CX3;!R](=[NX2]-[NX3;H1,H0]-[CX3](~[NX3,NX2])~[NX3,NX2])',
    'guanylhydrazone_t': '[CX3;!R]=[NX2]-[NX2]=[CX3]([NX3])[NX3]',
    'ClArOMe2': 'Clc1c(OC)c(OC)ccc1',
    'chlorodimethoxyphenyl': '[$(c1([Cl])c([#6,#1])ccc(OC)c1),$(c(Cl))]',
}.items()}
sel = sys.argv[1] if len(sys.argv) > 1 else 'guanyl'
out = []
smis = ids.smiles.tolist()
for i, s in enumerate(smis):
    if sel == 'guanyl':
        if 'NN' not in s and 'N=N' not in s and 'NN=' not in s:
            continue
    m = Chem.MolFromSmiles(s)
    if m is None:
        continue
    if sel == 'guanyl':
        if m.HasSubstructMatch(patts['guanylhydrazone']) or m.HasSubstructMatch(patts['guanylhydrazone_t']):
            out.append(i)
    elif sel == 'clome':
        q = Chem.MolFromSmarts(sys.argv[2])
        if 'Cl' in s and m.HasSubstructMatch(q):
            out.append(i)
print(len(out), 'identidades')
for i in out[:200]:
    r = ids.iloc[i]
    print(i, r.formula, round(r.mono_mass, 4), r.smiles)
