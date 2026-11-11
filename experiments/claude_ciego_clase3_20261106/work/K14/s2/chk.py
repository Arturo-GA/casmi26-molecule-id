import pandas as pd, sys
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
df = pd.read_csv('../pubchem_all.csv')
keys=set(df.key.astype(str))
te = rdMolStandardize.TautomerEnumerator()
def k14(smi):
    m=Chem.MolFromSmiles(smi)
    m=te.Canonicalize(m)
    return Chem.MolToInchiKey(m)[:14]
for line in open(sys.argv[1]):
    line=line.strip()
    if not line or line.startswith('#'): continue
    name,smi=line.split(None,1)
    m=Chem.MolFromSmiles(smi)
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    k=k14(smi)
    print(f"{name:28s} {CalcMolFormula(m):12s} {k} {'PUBCHEM' if k in keys else '-'}  {smi}")
