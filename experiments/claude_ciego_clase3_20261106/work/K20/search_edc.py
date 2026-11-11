import pandas as pd, numpy as np, json
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
X = r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index/'
d = pd.read_parquet(X + 'identities.parquet')
pats = {
 'acylurea_DMAP_on_acylN': Chem.MolFromSmarts('[#6]C(=O)N(CCCN(C)C)C(=O)NCC'),
 'acylurea_Et_on_acylN': Chem.MolFromSmarts('[#6]C(=O)N([CH2][CH3])C(=O)NCCCN(C)C'),
 'EDU_any': Chem.MolFromSmarts('CCNC(=O)NCCCN(C)C'),
 'EDC_frag_any': Chem.MolFromSmarts('[CH3][CH2][NX3]C(=[O,N])[NX3][CH2][CH2][CH2]N([CH3])[CH3]'),
 'O_acylisourea': Chem.MolFromSmarts('C(=O)OC(=N)N'),
}
hits = {k: [] for k in pats}
for i, (s, f, m) in enumerate(zip(d.smiles, d.formula, d.mono_mass)):
    if 'N' not in f: continue
    if f.count('N') < 2 and 'N2' not in f and 'N3' not in f: pass
    mol = Chem.MolFromSmiles(s)
    if mol is None: continue
    for k, p in pats.items():
        if mol.HasSubstructMatch(p):
            hits[k].append((i, round(m, 4), f, s))
for k, v in hits.items():
    print('==', k, len(v))
    for x in sorted(v, key=lambda t: t[1])[:80]:
        print('  ', x)
