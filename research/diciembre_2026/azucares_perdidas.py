import sys
sys.path.insert(0,'/tmp/rd0303')
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
print("rdkit", Chem.rdBase.rdkitVersion)
# Perdidas neutras construidas como moleculas reales y pesadas con RDKit (no de memoria)
perdidas = {
 "hexosa (glucosa/galactosa) -H2O":      "OCC1OC(O)C(O)C(O)C1O",
 "desoxihexosa (ramnosa/fucosa) -H2O":   "CC1OC(O)C(O)C(O)C1O",
 "pentosa (xilosa/arabinosa) -H2O":      "OCC1OC(O)C(O)C1O",
 "acido glucuronico -H2O":               "OC1OC(C(=O)O)C(O)C(O)C1O",
 "malonilo (como acido malonico -H2O)":  "OC(=O)CC(=O)O",
 "acetilo (como acido acetico -H2O)":    "CC(=O)O",
 "agua":                                 "O",
}
print("\n== perdidas neutras exactas (molecula menos un H2O de condensacion) ==")
H2O = ExactMolWt(Chem.MolFromSmiles("O"))
for n,s in perdidas.items():
    m = Chem.MolFromSmiles(s)
    if m is None: print("FAIL", n); continue
    full = ExactMolWt(m)
    loss = full if n=="agua" else full - H2O
    print(f"{n:38s} {CalcMolFormula(m):10s} intacta={full:9.4f}  perdida={loss:9.4f}")
