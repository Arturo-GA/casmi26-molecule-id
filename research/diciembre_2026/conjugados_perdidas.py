import sys
sys.path.insert(0,'/tmp/rd0303')
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
H2O = ExactMolWt(Chem.MolFromSmiles("O"))
conj = {
 "sulfato (de H2SO4)":        "OS(=O)(=O)O",
 "glucuronido (ac. glucuronico)":"OC1OC(C(=O)O)C(O)C(O)C1O",
 "glicina":                   "NCC(=O)O",
 "taurina":                   "NCCS(=O)(=O)O",
 "cisteina":                  "N[C@@H](CS)C(=O)O",
 "glutation":                 "N[C@@H](CCC(=O)N[C@@H](CS)C(=O)NCC(=O)O)C(=O)O",
 "acetilo (ac. acetico)":     "CC(=O)O",
 "metilo (metanol)":          "CO",
}
print("rdkit", Chem.rdBase.rdkitVersion)
print("\n== perdidas neutras de conjugacion (molecula libre menos H2O) ==")
for n,s in conj.items():
    m=Chem.MolFromSmiles(s)
    if m is None: print("FAIL",n); continue
    f=ExactMolWt(m)
    print(f"{n:32s} {CalcMolFormula(m):12s} libre={f:9.4f}  perdida={f-H2O:9.4f}")
# colision con las perdidas de azucar de la ronda 33
az={'hexosa':162.0528,'desoxihexosa':146.0579,'pentosa':132.0423,'glucuronido':176.0321}
print("\n== comprobacion: sulfato 79.9568 frente a sumas de azucares (a 10 ppm sobre 900 Da = 0.009 Da) ==")
import itertools
vals=set()
for n in range(1,5):
    for c in itertools.combinations_with_replacement(az,n):
        vals.add(round(sum(az[x] for x in c),4))
so3=79.9568
near=[v for v in sorted(vals) if abs(v-so3)<0.5]
print("sumas de azucar a menos de 0.5 Da del sulfato:", near if near else "ninguna")
