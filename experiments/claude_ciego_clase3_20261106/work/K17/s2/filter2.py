import sys, pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
df = pd.read_csv(sys.argv[1])
guan = Chem.MolFromSmarts('[NX3;!$(N-C=O)]~[CX3](~[NX3,NX2])~[NX3,NX2]')  # guanidine/amidine-like carbon with 3 N
guan3 = Chem.MolFromSmarts('[#7]~[#6](~[#7])~[#7]')
benz = Chem.MolFromSmarts('c1ccccc1')
ome = Chem.MolFromSmarts('c-O-[CH3]')
arCl = Chem.MolFromSmarts('c-Cl')
out=[]
for _,r in df.iterrows():
    m = Chem.MolFromSmiles(r['SMILES'])
    if m is None: continue
    fr = max(Chem.GetMolFrags(m, asMols=True), key=lambda x:x.GetNumHeavyAtoms())
    if len(Chem.GetMolFrags(m))>1: continue
    if fr.HasSubstructMatch(guan3) and fr.HasSubstructMatch(benz):
        out.append((r['frag'], r['CID'], r['PatentCount'], r['LiteratureCount'], len(fr.GetSubstructMatches(ome)), fr.HasSubstructMatch(arCl), Chem.MolToSmiles(fr)))
out.sort(reverse=True)
print(len(out))
for o in out: print('%.3f %-10s pat %-3s lit %-3s OMe %d arCl %s %s' % o)
