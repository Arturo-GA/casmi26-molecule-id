import sys, time, collections
sys.path.insert(0,'/tmp/rd0303')
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
te = rdMolStandardize.TautomerEnumerator()
def key(m):
    m = Chem.Mol(m); Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(te.Canonicalize(m))[:14]

CASOS = {
 'tanino_galoil_x3':'OC(=O)c1cc(O)c(O)c(O)c1OC(=O)c1cc(O)c(O)c(O)c1OC(=O)c1cc(O)c(O)c(O)c1',
 'vancomicina_frag':'O=C(O)C1NC(=O)C(Cc2ccc(O)cc2)NC(=O)C1Cc1ccc(O)c(O)c1',
 'rutina_like2':'OCC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O',
 'quercetina':'Oc1cc(O)c2c(=O)c(O)c(-c3ccc(O)c(O)c3)oc2c1',
 'trigaloilo':'O=C(OC(=O)c1cc(O)c(O)c(O)c1)c1cc(O)c(O)c(O)c1C(=O)Oc1cc(O)c(O)c(O)c1',
 'antocianidina':'Oc1cc(O)c2cc(O)c(-c3ccc(O)c(O)c3)[o+]c2c1',
 'tetraciclina':'CC1(O)C2CC3C(=C(O)c4c(O)cccc4C3(C)O)C(=O)C2=C(O)C(C(N)=O)=C1O',
 'naringenina':'Oc1ccc(C2CC(=O)c3c(O)cc(O)cc3O2)cc1',
 'digaloilo':'O=C(Oc1cc(O)c(O)c(O)c1)c1cc(O)c(O)c(O)c1',
}
print('rdkit', Chem.rdBase.rdkitVersion)
print('\n=== distribucion de claves y test barato de 3 puntos ===')
print(f'{"caso":20s} {"n_taut":>7s} {"estado":>21s} {"claves/200":>10s} {"mayoria":>8s} {"orig=may":>9s} {"flag3":>6s} {"t_ms":>7s}')
for n,s in CASOS.items():
    m = Chem.MolFromSmiles(s)
    if m is None: print(n,'NO PARSEA'); continue
    res = te.Enumerate(Chem.Mol(m)); tauts=list(res)
    c = collections.Counter()
    for t in tauts[:200]:
        try: c[key(t)]+=1
        except Exception: pass
    may,cnt = c.most_common(1)[0]
    ko = key(m)
    # test barato: original + primer + ultimo tautomero
    t0=time.time()
    res2 = te.Enumerate(Chem.Mol(m)); l2=list(res2)
    ks3 = {key(m), key(l2[0]), key(l2[-1])}
    t3=(time.time()-t0)*1000
    flag = len(ks3)>1
    print(f'{n:20s} {len(tauts):7d} {str(res.status).split(".")[-1]:>21s} {len(c):10d} {cnt/sum(c.values()):8.2f} {str(ko==may):>9s} {str(flag):>6s} {t3:7.0f}')
    if len(c)>1: print('     reparto:', dict(c.most_common(6)))
