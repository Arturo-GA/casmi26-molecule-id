from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
enum=rdMolStandardize.TautomerEnumerator()
def k_plain(s,stereo=True):
    m=Chem.MolFromSmiles(s)
    if m is None: return None
    if not stereo: Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(m)[:14]
def k_metric(s,stereo=True):
    m=Chem.MolFromSmiles(s)
    if m is None: return None
    if not stereo: Chem.RemoveStereochemistry(m)
    try: return Chem.MolToInchiKey(enum.Canonicalize(m))[:14]
    except Exception: return None
smis={
"glucosa":"OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
"ascorbico":"OC[C@H](O)[C@H]1OC(=O)C(O)=C1O",
"naringenina":"Oc1ccc(cc1)[C@@H]1CC(=O)c2c(O)cc(O)cc2O1",
"catequina":"Oc1cc(O)c2C[C@H](O)[C@H](Oc2c1)c1ccc(O)c(O)c1",
"taxifolina":"Oc1ccc(cc1O)[C@@H]1Oc2cc(O)cc(O)c2C(=O)[C@@H]1O",
"salicina":"OC[C@H]1O[C@@H](Oc2ccccc2CO)[C@H](O)[C@@H](O)[C@@H]1O",
"testosterona":"C[C@]12CC[C@H]3[C@@H](CCC4=CC(=O)CC[C@]34C)[C@@H]1CCC2=O",
"mentol":"CC(C)[C@H]1CC[C@@H](C)C[C@H]1O",
"quercetina":"Oc1cc(O)c2C(=O)C(O)=C(Oc2c1)c1ccc(O)c(O)c1",
"curcumina":"COc1cc(C=CC(=O)CC(=O)C=Cc2ccc(O)c(OC)c2)ccc1O",
"2-acetilciclohexanona":"CC(=O)C1CCCCC1=O",
"rutinosa_aglicon_kaempferol":"Oc1ccc(cc1)-c1oc2cc(O)cc(O)c2c(=O)c1O",
}
dif_t=dif_s=0; n=0
print(f"{'compuesto':30s} {'plano':15s} {'metr+estereo':15s} {'metr-estereo':15s}  cambios")
for nm,s in smis.items():
    a=k_plain(s); b=k_metric(s,True); c=k_metric(s,False)
    if a is None: print(f"{nm:30s} SMILES INVALIDO"); continue
    n+=1
    ch=[]
    if a!=b: ch.append("tautomero cambia la clave"); dif_t+=1
    if b!=c: ch.append("quitar estereo cambia la clave"); dif_s+=1
    print(f"{nm:30s} {a:15s} {b:15s} {str(c):15s}  {'; '.join(ch) or '-'}")
print(f"\nvalidos {n}; la canonicalizacion de tautomeros cambia la clave en {dif_t}; quitar estereo la cambia en {dif_s}")
