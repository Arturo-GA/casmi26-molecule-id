import numpy as np, json, collections, pandas as pd
from pathlib import Path
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
D=Path(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/tools/analog_index')
man=json.loads((D/'manifest.json').read_text())
inv_add={v:k for k,v in man['adducts'].items()}; inv_lib={v:k for k,v in man['libs'].items()}
ids=pd.read_parquet(D/'identities.parquet')
ident=np.load(D/'ident.npy'); add=np.load(D/'adduct.npy'); lib=np.load(D/'lib.npy')
pats={'NacylAA_acid':'[CX4][CX3](=O)[NX3H1][CX4H1]([CH2]c1ccccc1)C(=O)[OH]',
      'NacylAA_any_acid':'[#6][CX3](=O)[NX3H1][CX4H1]C(=O)[OH]',
      'arylacetate_amide':'CC(=O)Oc1ccc(CC[NH]C(=O)C)cc1',
      'anilide_ester':'[CH3]OC(=O)CC[CH2]C(=O)[NH]c1ccccc1',
      'aryl_acetate':'[CH3]C(=O)Oc1ccccc1'}
for name,s in pats.items():
    q=Chem.MolFromSmarts(s)
    hit=[]
    for i,smi in enumerate(ids.smiles.tolist()):
        if name.startswith('NacylAA') and 'C(=O)O' not in smi: continue
        if name=='anilide_ester' and 'OC' not in smi: continue
        m=Chem.MolFromSmiles(smi)
        if m is not None and m.HasSubstructMatch(q): hit.append(i)
    hit=set(hit)
    sel=np.isin(ident, list(hit))
    c=collections.Counter(inv_add[int(a)] for a in add[sel])
    cl=collections.Counter((inv_lib[int(l)],inv_add[int(a)]) for l,a in zip(lib[sel],add[sel]) if inv_add[int(a)] in ('[M+NH4]+','[M+H]+'))
    print(name, 'identities', len(hit), 'spectra', int(sel.sum()), dict(c.most_common(6)))
    print('   ', dict(cl.most_common(10)))
