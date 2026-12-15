import sys
sys.path.insert(0,'/tmp/rd0303')
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
te = rdMolStandardize.TautomerEnumerator()
print("rdkit", Chem.rdBase.rdkitVersion)
def key(s):
    try:
        m=Chem.MolFromSmiles(s)
        if m is None: return None
        Chem.RemoveStereochemistry(m)
        return Chem.MolToInchiKey(te.Canonicalize(m))[:14]
    except (ValueError,RuntimeError,TypeError):
        return None
pares = [
 ("nitro cargado vs pentavalente", "c1ccccc1[N+](=O)[O-]", "c1ccccc1N(=O)=O"),
 ("N-oxido cargado vs pentavalente", "C[N+](C)(C)[O-]", "CN(C)(C)=O"),
 ("azida cargada vs no cargada", "CC[N-][N+]#N", "CCN=[N+]=[N-]"),
 ("aromatico vs kekule", "c1ccccc1O", "C1=CC=CC=C1O"),
 ("H explicitos vs implicitos", "[CH3][CH2][OH]", "CCO"),
 ("isotopo 13C vs normal", "[13CH3]CO", "CCO"),
 ("deuterio vs hidrogeno", "[2H]C([2H])([2H])CO", "CCO"),
 ("sulfoxido cargado vs doble enlace", "C[S+](C)[O-]", "CS(C)=O"),
 ("estereo mejorado (grupo OR) vs plano", "C[C@H](N)C(=O)O |o1:1|", "CC(N)C(=O)O"),
 ("carga formal en carboxilato vs acido", "CC(=O)[O-]", "CC(=O)O"),
]
print(f'\n{"caso":42s} {"A":16s} {"B":16s} resultado')
for n,a,b in pares:
    ka,kb = key(a), key(b)
    r = "IGUAL" if (ka is not None and ka==kb) else ("A ILEGIBLE" if ka is None else ("B ILEGIBLE" if kb is None else "DISTINTA"))
    print(f'{n:42s} {str(ka):16s} {str(kb):16s} {r}')
