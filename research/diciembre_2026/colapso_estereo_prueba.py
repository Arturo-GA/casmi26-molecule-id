import sys
sys.path.insert(0,'/tmp/rd0303')
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
RDLogger.DisableLog('rdApp.*')
print("rdkit", Chem.rdBase.rdkitVersion)

def key(s):
    m = Chem.MolFromSmiles(s)
    if m is None: return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(m))[:14]

# 5 SMILES reales leidos de structures.csv de HSQC-Atlas (Zenodo 24566286)
reales = [
 ("CC(C)=C1CCC2(C)OC2C1=O","Terpenoids"),
 ("CC(=O)OC1C(C)CC2(O)N3CCCC4C(=O)CC1C42CCC3","Alkaloids"),
 ("C=CC1(C)C(=O)C=C2C(=CCC3C(C)(C)C(=O)CCC23C)C1O","Terpenoids"),
 ("COc1ccc(OC)c2c1[nH]c1cc(O)c(C)cc12","Alkaloids"),
 ("CCCC1=C(CO)C(=O)OCC1","Terpenoids"),
]
print("\n== estructuras reales: centros estereogenicos potenciales ==")
tot=0
for s,c in reales:
    m=Chem.MolFromSmiles(s)
    if m is None:
        print("PARSE FAIL", s); continue
    si=Chem.FindPotentialStereo(m)
    nat=sum(1 for e in si if str(e.type)=='Atom_Tetrahedral')
    nbo=sum(1 for e in si if str(e.type)=='Bond_Double')
    f=rdMolDescriptors.CalcMolFormula(m)
    print(f"{c:11s} {f:14s} centros_at={nat} dobles={nbo} 2^n={2**(nat+nbo):6d}  {key(s)}")
    tot+=nat+nbo

print("\n== colapso: todos los estereoisomeros dan la MISMA clave ==")
for s,c in reales[:3]:
    m=Chem.MolFromSmiles(s)
    opts=StereoEnumerationOptions(maxIsomers=64, onlyUnassigned=True, unique=True)
    iso=[Chem.MolToSmiles(x) for x in EnumerateStereoisomers(m,opts)]
    ks={key(x) for x in iso}
    print(f"{c:11s} isomeros_generados={len(iso):3d} claves_distintas={len(ks)}")
