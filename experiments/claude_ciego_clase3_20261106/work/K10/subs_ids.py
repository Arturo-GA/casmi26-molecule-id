"""Substructure scan over train identities (tools/analog_index/identities.parquet)."""
import sys
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
ids = pd.read_parquet(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index/identities.parquet')
pats = [(s, Chem.MolFromSmarts(s)) for s in sys.argv[1:]]
# prefilter by substring heuristics to save time
out = {s: [] for s, _ in pats}
for smi, f in zip(ids.smiles, ids.formula):
    if 'N' not in smi:
        continue
    m = Chem.MolFromSmiles(smi)
    if m is None:
        continue
    for s, p in pats:
        if m.HasSubstructMatch(p):
            out[s].append((f, smi))
for s in out:
    print('=' * 80); print(s, len(out[s]))
    for f, smi in out[s][:80]:
        print('  ', f, smi)
