import sys, pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
df = pd.read_csv(sys.argv[1])
# aminoguanidine hydrazone motif, any tautomer: C=N-N-C(N)N or C=N-N=C(N)N
pats = {
 'guanylhydrazone': Chem.MolFromSmarts('[CX3]=[NX2]-[NX2,NX3]~[CX3](~[NX3,NX2])~[NX3,NX2]'),
 'aminoguanidine_any': Chem.MolFromSmarts('[#7]-[#7]~[#6](~[#7])~[#7]'),
 'arylCl': Chem.MolFromSmarts('c-Cl'),
 'ArOMe': Chem.MolFromSmarts('c-O-[CH3]'),
}
rows=[]
for _,r in df.iterrows():
    m = Chem.MolFromSmiles(r['SMILES'])
    if m is None: continue
    frags = Chem.GetMolFrags(m, asMols=True)
    big = max(frags, key=lambda x: x.GetNumHeavyAtoms())
    salt = len(frags)>1
    hasCl_cov = big.HasSubstructMatch(Chem.MolFromSmarts('[Cl]'))
    d = {k: len(big.GetSubstructMatches(p)) for k,p in pats.items()}
    rows.append(dict(CID=r['CID'], key=r['key'], pat=r['PatentCount'], lit=r['LiteratureCount'], frag=round(r['frag'],3), salt=salt, Clcov=hasCl_cov, **d, smi=Chem.MolToSmiles(big)))
o = pd.DataFrame(rows)
print('total', len(o), 'salts', o.salt.sum(), 'covalent Cl', o.Clcov.sum())
sel = o[(o.aminoguanidine_any>0)]
print('with aminoguanidine motif:', len(sel))
print(sel.sort_values('frag', ascending=False).to_string())
