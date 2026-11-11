import json, numpy as np, pandas as pd, sys
from pathlib import Path
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
d = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
man = json.loads((d/'manifest.json').read_text())
ids = pd.read_parquet(d/'identities.parquet')
mode = np.load(d/'mode.npy'); add = np.load(d/'adduct.npy'); ident = np.load(d/'ident.npy')
mh = man['adducts']['[M+H]+']
mono = ids.mono_mass.to_numpy()
pats = {k: Chem.MolFromSmarts(v) for k, v in {
 'phenethylN': '[cH]1[cH][cH][cH][cH]c1[CH2][CH2][NX3]',
 'phenethylN_noEtOther': '[cH]1[cH][cH][cH][cH]c1[CH2][CH2][NX3]',
}.items()}
small = ids[(ids.mono_mass < 330)]
tg = {}
for i, s in zip(small.index, small.smiles):
    m = Chem.MolFromSmiles(s)
    if m is None: continue
    if m.HasSubstructMatch(pats['phenethylN']):
        # count CH2CH2 units not part of phenethyl: approximate via ethyl/ethylene groups count
        n_cc = len(m.GetSubstructMatches(Chem.MolFromSmarts('[CH2,CH3;!$([CH2]c)][CH2;!$([CH2]c)]')))
        tg[i] = n_cc
sel = np.flatnonzero(np.isin(ident, np.array(list(tg))) & (mode == 1) & (add == mh))
mz = np.load(d/'mz.npy', mmap_mode='r'); w = np.load(d/'w.npy', mmap_mode='r')
rows = []
for r in sel:
    i = int(ident[r]); P = mono[i] + 1.007276
    m = np.asarray(mz[r]); ww = np.asarray(w[r], float)**2
    j = np.abs((P - m) - 28.0313) <= 0.005
    rows.append((i, tg[i], ww[j].max() if j.any() else 0.0))
df = pd.DataFrame(rows, columns=['i', 'n_other_CH2CH2', 'c2h4'])
g = df.groupby('i').agg(n_other=('n_other_CH2CH2', 'first'), c2h4=('c2h4', 'max'))
print('phenethyl-N identities:', len(g))
for flag, sub in g.groupby(g.n_other > 0):
    print(f'other CH2CH2 present={flag}: n={len(sub)}, frac with C2H4 loss>0: {np.mean(sub.c2h4 > 0):.2f}, >=0.01: {np.mean(sub.c2h4 >= 0.01):.2f}')
print(g[(g.n_other == 0) & (g.c2h4 > 0)].assign(smiles=lambda x: [ids.iloc[i].smiles for i in x.index]).head(15).to_string())
