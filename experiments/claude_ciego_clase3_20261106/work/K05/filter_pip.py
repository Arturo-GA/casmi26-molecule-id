"""Filter PubChem C13H19N set: classify NH-piperidines (ring otherwise unsubstituted) bearing one C8H9 group."""
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
df = pd.read_csv(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K05/pubchem_C13H19N_all.csv')
print(len(df))
pip = Chem.MolFromSmarts('[NX3;H1;!$(N=*)]1[CX4][CX4][CX4][CX4][CX4]1')
out = []
for r in df.itertuples():
    m = Chem.MolFromSmiles(r.ConnectivitySMILES)
    if m is None: continue
    for match in m.GetSubstructMatches(pip):
        ring = set(match)
        n = match[0]
        # substituents on ring carbons
        subs = []
        for a in match[1:]:
            at = m.GetAtomWithIdx(a)
            for nb in at.GetNeighbors():
                if nb.GetIdx() not in ring:
                    subs.append((match.index(a), nb.GetIdx()))
        if len(subs) == 1:
            pos = subs[0][0]  # 1 or 5 -> C2/C6 ; 2,4 -> C3/C5 ; 3 -> C4
            posname = {1: 'C2', 5: 'C2', 2: 'C3', 4: 'C3', 3: 'C4'}[pos]
            nb = m.GetAtomWithIdx(subs[0][1])
            typ = 'aryl' if nb.GetIsAromatic() else ('benzylic' if any(x.GetIsAromatic() for x in nb.GetNeighbors()) else 'alkyl/other')
            out.append(dict(pos=posname, typ=typ, pop=r.pop, pat=r.PatentCount, lit=r.LiteratureCount, cid=r.CID, title=str(r.Title)[:40], smi=r.ConnectivitySMILES))
        break
o = pd.DataFrame(out).sort_values(['pos', 'typ', 'pop'], ascending=[True, True, False])
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300); pd.set_option('display.max_colwidth', 70)
print(o.groupby(['pos', 'typ']).size())
print(o.to_string(index=False))
o.to_csv(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K05/pip_monosub.csv', index=False)
