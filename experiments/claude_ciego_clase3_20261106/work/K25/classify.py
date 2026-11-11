import pandas as pd
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
df = pd.read_csv('pubchem_C12H15NO_all.csv')
print(len(df), df.columns.tolist())
P = {
 'phenethylN': '[cH]1[cH][cH][cH][cH]c1[CH2][CH2][NX3]',
 'phenethylN_CH2': '[cH]1[cH][cH][cH][cH]c1[CH2][CH2][NX3][CH2,CH3]',
 'amethylbenzylN': '[cH]1[cH][cH][cH][cH]c1[CH]([CH3])[NX3]',
 'methylbenzylN': '[CH3]c1ccccc1.[CH2;!R]([NX3])c',
 'xylylN_aryl': '[CH3]c.[CH3]c.[NX3]c',
 'ethylarylN': '[CH3][CH2]c.[NX3]c',
 'THIQ': 'c12ccccc1CCNC2',
 'azetidine': '[N;R1]1CCC1',
 'pyrrolidin2one_N': 'O=C1CCCN1',
 'b_lactam': 'O=C1CCN1',
 'propanoylN': '[CH3][CH2]C(=O)[NX3]',
 'benzyl_unsub': '[cH]1[cH][cH][cH][cH]c1[CH2][N,O,S,C;!$([CH2][CH2])]',
 'benzoyl': 'c1ccccc1C(=O)',
 'OH': '[OX2H]',
}
P = {k: Chem.MolFromSmarts(v) for k, v in P.items()}
rows = []
for r in df.itertuples():
    m = Chem.MolFromSmiles(r.ConnectivitySMILES)
    if m is None: continue
    if Chem.GetFormalCharge(m) != 0 or '.' in r.ConnectivitySMILES: continue
    flags = [k for k, p in P.items() if m.HasSubstructMatch(p)]
    rows.append((r.CID, r.pop, r.frag, r.ConnectivitySMILES, str(r.Title)[:50], flags))
out = pd.DataFrame(rows, columns=['CID','pop','frag','smiles','title','fl'])
out.to_pickle('classified.pkl')
for cls in ['phenethylN','amethylbenzylN','THIQ','azetidine','b_lactam','pyrrolidin2one_N']:
    sub = out[out.fl.apply(lambda f: cls in f)].sort_values(['frag','pop'], ascending=False)
    print(f'===== {cls}: {len(sub)}')
    for r in sub.head(40).itertuples():
        print(f'  CID {r.CID:<10} pop {r.pop:<5} frag {r.frag:.3f} {r.smiles:45s} {r.title} {",".join(r.fl)}')
