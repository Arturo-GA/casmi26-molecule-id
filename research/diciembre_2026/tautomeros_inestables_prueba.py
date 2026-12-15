import sys
sys.path.insert(0,'/tmp/rd0303')
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
te = rdMolStandardize.TautomerEnumerator()
def key_from_mol(m):
    m = Chem.Mol(m)
    Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(te.Canonicalize(m))[:14]
casos = {
 "rutina-like C27H30O17 (cap alcanzado)":
   "OCC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O",
 "tanino galoil x3 C21H14O15 (cap alcanzado)":
   "OC(=O)c1cc(O)c(O)c(O)c1OC(=O)c1cc(O)c(O)c(O)c1OC(=O)c1cc(O)c(O)c(O)c1",
 "trisacarido de flavona C33H40O21 (completo)":
   "OCC1OC(OCC2OC(OCC3OC(Oc4c(-c5ccc(O)cc5)oc5cc(O)cc(O)c5c4=O)C(O)C(O)C3O)C(O)C(O)C2O)C(O)C(O)C1O",
}
print("rdkit", Chem.rdBase.rdkitVersion)
print("\nPrueba: todos los tautomeros que el propio RDKit enumera, canonicalizados,")
print("deberian dar LA MISMA clave. Si no, un candidato escrito como otro tautomero fallaria.\n")
for nombre, smi in casos.items():
    m = Chem.MolFromSmiles(smi)
    res = te.Enumerate(m)
    tauts = list(res)
    base = key_from_mol(m)
    ks = {}
    for t in tauts[:200]:
        k = key_from_mol(t)
        ks.setdefault(k, 0); ks[k] += 1
    print(f"{nombre}")
    print(f"  tautomeros probados={min(len(tauts),200)} de {len(tauts)}  estado={res.status}")
    print(f"  clave de la forma original = {base}")
    print(f"  claves distintas entre los tautomeros = {len(ks)}  -> {dict(list(ks.items())[:4])}")
    print(f"  {'OK: todos colapsan a la misma' if len(ks)==1 and base in ks else 'ATENCION: NO colapsan'}\n")
