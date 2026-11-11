import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
df = pd.read_csv(r"C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K09/pubchem_C17H16N2S.csv")
Q = {
 'PhThiazol2amine_core(4or5-Ph, exoN)': '[#7;!R]-c1nc([#1,#6])c([#1,#6])s1',
 '4Ph_thiazol_2N': '[#7]~c1nc(-c2[cH][cH][cH][cH][cH]2)[cH]s1',
 '5Ph_thiazol_2N': '[#7]~c1n[cH]c(-c2[cH][cH][cH][cH][cH]2)s1',
 'thiazoline_imine_4Ph': 'N=c1sc[c](-c2ccccc2)n1[CX4]',
}
pats = {k: Chem.MolFromSmarts(v) for k,v in Q.items()}
out = {}
for k,p in pats.items():
    rows=[]
    for _,r in df.iterrows():
        m = Chem.MolFromSmiles(r.SMILES)
        if m is None: continue
        if m.HasSubstructMatch(p): rows.append(r)
    out[k]=rows
for k in ['4Ph_thiazol_2N','5Ph_thiazol_2N','thiazoline_imine_4Ph']:
    print('=====', k, len(out[k]))
    for r in sorted(out[k], key=lambda r: -(r.PatentCount+r.LiteratureCount)):
        print(f"CID {r.CID:<10} pat {r.PatentCount:<4} lit {r.LiteratureCount:<3} frag {r.frag:.3f} key {r.key} {r.SMILES}  | {str(r.Title)[:60]}")
