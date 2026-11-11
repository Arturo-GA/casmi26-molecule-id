import pandas as pd
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
df = pd.read_csv('train_steroids.csv')
pats = {
 'methyl_ester_any': '[CX3](=O)O[CH3]',
 'side_amide_any': '[CH1](C)CCC(=O)[NX3]',
 'side_GluAmide': '[CH1](C)CCC(=O)N[CH1](CCC(=O)O)C(=O)O',
 'side_Glu_OMe_any': '[CH1](C)CCC(=O)N[CH1](CCC(=O)O*)C(=O)O*',
 'N_ring_aminoacid': '[CR;r6][NX3;!$(N-C=O)][CX4]C(=O)[OX2]',
 'ring_O_ester_aminoacyl': '[CR;r6]OC(=O)[CX4][NX3]',
}
P = {k: Chem.MolFromSmarts(v) for k, v in pats.items()}
cnt = {k: 0 for k in pats}
hits = []
for _, r in df.iterrows():
    m = Chem.MolFromSmiles(r.smiles)
    f = {k: m.HasSubstructMatch(p) for k, p in P.items()}
    for k in f: cnt[k] += f[k]
    if f['methyl_ester_any'] and (f['side_amide_any'] or f['N_ring_aminoacid']):
        hits.append(('MeEster', r.formula, r.smiles))
    if f['ring_O_ester_aminoacyl']:
        hits.append(('RingAminoacylEster', r.formula, r.smiles))
    if f['side_GluAmide'] and f['N_ring_aminoacid']:
        hits.append(('GluAmide+ringN', r.formula, r.smiles))
print(cnt)
for h in hits[:80]:
    print(*h)
