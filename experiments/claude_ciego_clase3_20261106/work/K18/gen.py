from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
amines = {
 'Ile':  'CCC(C)C(NC(=O){R})C(=O)OCC',
 'Leu':  'CC(C)CC(NC(=O){R})C(=O)OCC',
 'tLeu': 'CC(C)(C)C(NC(=O){R})C(=O)OCC',
 'aMeVal':'CC(C)C(C)(NC(=O){R})C(=O)OCC',
 'Nle':  'CCCCC(NC(=O){R})C(=O)OCC',
 'Deg':  'CCC(CC)(NC(=O){R})C(=O)OCC',
 'aMeNva':'CCCC(C)(NC(=O){R})C(=O)OCC',
}
acyls = {
 'pent4yn':'CCC#C', '2Mebut3yn':'C(C)C#C', 'pent3yn':'CC#CC', 'pent2yn':'C#CCC',
 'pentadien24':'/C=C/C=C', 'MeCyprop':'C1CC1=C', 'cbut2en':'C1C=CC1', 'cbut1en':'C1=CCC1',
 'pentadien34':'CC=C=C', 'pentadien23':'C=C=CC', 'MeBut3en2':'C(=C)C=C', 'bicbut':'C12CC1C2',
 'cypropylidene':'C=C1CC1', 'Mecypropen2':'C1C(C)=C1', 'Mecypropen1':'C1(C)C=C1',
}
out=[]
for an,a in amines.items():
    for cn,c in acyls.items():
        smi=a.format(R=c)
        m=Chem.MolFromSmiles(smi)
        assert m is not None, smi
        f=CalcMolFormula(m)
        assert f=='C13H21NO3',(smi,f)
        out.append((an,cn,Chem.MolToSmiles(m)))
# N-alkyl / other alternatives
extra = {
 'furfuryl-Ile':'CCC(C)C(NCc1ccco1)C(=O)OCC',
 'furfuryl-Leu':'CC(C)CC(NCc1ccco1)C(=O)OCC',
 '3furylmethyl-Ile':'CCC(C)C(NCc1ccoc1)C(=O)OCC',
 'enaminone-Ile':'CCC(C)C(NC1=CC(=O)CC1)C(=O)OCC',
 'enaminone-Leu':'CC(C)CC(NC1=CC(=O)CC1)C(=O)OCC',
 'NMeVal-pent4yn':'CC(C)C(N(C)C(=O)CCC#C)C(=O)OCC',
 'NPrAla-pent4yn':'CCCN(C(=O)CCC#C)C(C)C(=O)OCC',
 'NEtAbu-pent4yn':'CCN(C(=O)CCC#C)C(CC)C(=O)OCC',
}
for k,s in extra.items():
    m=Chem.MolFromSmiles(s); assert CalcMolFormula(m)=='C13H21NO3',(k,CalcMolFormula(m))
    out.append((k,'',Chem.MolToSmiles(m)))
with open('C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K18/cands_all.txt','w') as fh:
    for an,cn,s in out: fh.write(s+'\n')
with open('C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K18/cands_all_labels.tsv','w') as fh:
    for an,cn,s in out: fh.write(f'{an}\t{cn}\t{s}\n')
print(len(out))
