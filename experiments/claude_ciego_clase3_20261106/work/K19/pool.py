# list distinct N-substituents (amines) used in train ring-N cholane family, by breaking ring C-N bond
import collections
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
from pathlib import Path
D = Path(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index")
ids = pd.read_parquet(D/'identities.parquet')
T = Chem.MolFromSmarts('[C:1]1[C:2][C:3][C:4][C:5]2[C:6][C:7][C:8]3[C:9]([C:10]12[CH3:19])[C:11][C:12][C:13]4([CH3:18])[C:14]3[C:15][C:16][C:17]4[C:20]([CH3:21])[C:22][C:23][C:24]=O')
cnt = collections.Counter(); cores = collections.defaultdict(set)
for i, r in ids.iterrows():
    s = r.smiles
    if 'N' not in s or len(s) > 220: continue
    m = Chem.MolFromSmiles(s)
    if m is None: continue
    mt = m.GetSubstructMatch(T)
    if not mt: continue
    core = set(mt)
    for ai in mt:
        a = m.GetAtomWithIdx(ai)
        for nb in a.GetNeighbors():
            if nb.GetIdx() in core or nb.GetSymbol() != 'N': continue
            em = Chem.RWMol(m); em.RemoveBond(a.GetIdx(), nb.GetIdx())
            frags = Chem.GetMolFrags(em.GetMol(), asMols=True, sanitizeFrags=False)
            for f in frags:
                if f.GetNumAtoms() < 30 and any(x.GetSymbol() == 'N' for x in f.GetAtoms()):
                    try:
                        f.UpdatePropertyCache(strict=False); Chem.SanitizeMol(f)
                        sm = Chem.MolToSmiles(Chem.MolFromSmiles(Chem.MolToSmiles(f)))
                    except Exception:
                        continue
                    cnt[sm] += 1
                    # core tag: C24 group
                    tag = 'Gly' if m.HasSubstructMatch(Chem.MolFromSmarts('CCC(=O)NCC(=O)[OH]')) else ('acid' if m.HasSubstructMatch(Chem.MolFromSmarts('C(C)CCC(=O)[OH]')) else 'other')
                    cores[sm].add(tag)
for sm, n in sorted(cnt.items(), key=lambda x: -x[1]):
    print(n, sm, sorted(cores[sm]))
