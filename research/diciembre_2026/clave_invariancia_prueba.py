import sys, time; sys.path.insert(0,'/tmp/rd0303')
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
import rdkit; print("rdkit", rdkit.__version__)
RDLogger.DisableLog('rdApp.*')
enum=rdMolStandardize.TautomerEnumerator()
def key(s):
    m=Chem.MolFromSmiles(s)
    if m is None: return None,0.0
    t=time.time()
    try: k=Chem.MolToInchiKey(enum.Canonicalize(m))[:14]
    except Exception as e: k="FALLA:"+type(e).__name__
    return k, time.time()-t

mols={
 "rutina":"OC[C@H]1O[C@@H](Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)[C@H](O)[C@@H](O)[C@@H]1O[C@@H]1O[C@@H](C)[C@H](O)[C@@H](O)[C@H]1O",
 "hesperidina":"COc1ccc([C@@H]2CC(=O)c3c(O)cc(O[C@@H]4O[C@H](CO[C@@H]5O[C@@H](C)[C@H](O)[C@@H](O)[C@H]5O)[C@@H](O)[C@H](O)[C@H]4O)cc3O2)cc1O",
 "quercetina":"Oc1cc(O)c2C(=O)C(O)=C(Oc2c1)c1ccc(O)c(O)c1",
 "glicirricina_aglicon":"CC1(C)[C@@H](O)CC[C@]2(C)[C@H]1CC[C@]1(C)[C@@H]2CC=C2[C@@H]3CC(C)(C)CC[C@]3(C(=O)O)CC[C@]21C",
}
print(f"{'molecula':24s} {'clave':15s} {'s':>7s}  {'invariante a como se escriba':s}")
for nm,s in mols.items():
    k,dt=key(s)
    m=Chem.MolFromSmiles(s)
    keys={k}
    for i in range(6):
        rs=Chem.MolToSmiles(m, doRandom=True, canonical=False)
        k2,_=key(rs); keys.add(k2)
    print(f"{nm:24s} {str(k):15s} {dt:7.3f}  {'si' if len(keys)==1 else 'NO -> '+str(sorted(keys))}")

print()
print("pares de tautomeros reales de la misma molecula:")
pairs={
 "quercetina ceto/enol":("Oc1cc(O)c2C(=O)C(O)=C(Oc2c1)c1ccc(O)c(O)c1","Oc1cc(O)c2c(O)c(O)c(-c3ccc(O)c(O)c3)oc2c1"),
 "2-acetilciclohexanona":("CC(=O)C1CCCCC1=O","CC(O)=C1CCCCC1=O"),
 "guanina lactama/lactima":("Nc1nc2[nH]cnc2c(=O)[nH]1","Nc1nc(O)c2nc[nH]c2n1"),
}
for nm,(a,b) in pairs.items():
    ka,_=key(a); kb,_=key(b)
    print(f"  {nm:26s} {str(ka):15s} {str(kb):15s} {'misma clave' if ka==kb else 'CLAVES DISTINTAS'}")
