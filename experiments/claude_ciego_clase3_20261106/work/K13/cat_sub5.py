# Patrones de hidroxilacion del nucleo colanico en train (conteo por posiciones de OH)
import sys, collections
sys.path.insert(0, r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools")
import casetools as ct
from rdkit import Chem
# nucleo 5b-colano numerado via SMARTS con mapa de atomos para C1..C24
core = Chem.MolFromSmarts('[CH3:21][CH1:20]([CH2:22][CH2:23][C:24](=O))[CH1:17]1[CH2:16][CH2:15][CH1:14]2[CH1:8]3[C:7][C:6][CH1:5]4[C:4][C:3][C:2][C:1][C:10]4([CH3:19])[CH1:9]3[C:11][C:12][C:13]12[CH3:18]')
df = ct._catalog_df()
tr = df[(df.source & 1) > 0]
cnt = collections.Counter(); ex = {}
for s in tr.smiles:
    mol = Chem.MolFromSmiles(s)
    if mol is None: continue
    m = mol.GetSubstructMatch(core)
    if not m: continue
    idx = {core.GetAtomWithIdx(i).GetAtomMapNum(): a for i, a in enumerate(m)}
    pos = []
    for num in (1,2,3,4,6,7,11,12,15,16):
        at = mol.GetAtomWithIdx(idx[num])
        for nb in at.GetNeighbors():
            if nb.GetIdx() in m: continue
            b = mol.GetBondBetweenAtoms(at.GetIdx(), nb.GetIdx())
            tag = {('O',1):'OH',('O',2):'oxo',('N',1):'N'}.get((nb.GetSymbol(), int(b.GetBondTypeAsDouble())), nb.GetSymbol())
            if nb.GetSymbol()=='O' and b.GetBondTypeAsDouble()==1 and nb.GetDegree()>1: tag='OR'
            pos.append(f'{num}{tag}')
    k = ','.join(pos)
    cnt[k] += 1; ex.setdefault(k, s)
for k, v in cnt.most_common(60):
    print(v, k, ex[k][:110])
