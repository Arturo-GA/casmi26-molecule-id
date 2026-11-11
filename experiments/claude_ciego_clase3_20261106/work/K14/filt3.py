import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
e = pd.read_csv('ethyl_esters.csv')
s=open('ee_scored.txt').read().splitlines()
fr={}
for l in s:
    p=l.split()
    if p and p[0]=='frag': fr[p[-1]]=float(p[1])
e['frag']=e.smi.map(fr)
pats = {
 'NH_or_OH': '[#7,#8;!H0]',
 'arom_ester': 'cC(=O)O[CH2][CH3]',
 'bicyclic_arom': '[R2;a]',
 'pyrazolopyridine': 'c1cc2cn[nX3]c2nc1',
 'peri_like': '[CH3,CH2,CH1;!R]c1[n,c]*c2c1c(C(=O)OCC)***2',
}
P = {k: Chem.MolFromSmarts(v) for k,v in pats.items()}
for k,p in P.items():
    e[k] = [int(Chem.MolFromSmiles(x).HasSubstructMatch(p)) for x in e.smi]
x = e[(e.NH_or_OH==1)&(e.arom_ester==1)].sort_values('frag', ascending=False)
print('aromatic ethyl esters with NH/OH:', len(x))
for r in x.itertuples(): print(r.cid, r.pop, round(r.frag,3), r.bicyclic_arom, r.smi)
