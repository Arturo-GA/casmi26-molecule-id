import sys, time
sys.path.insert(0,'/tmp/rd0303')
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
print('rdkit', __import__('rdkit').__version__)

def key(m):
    m = Chem.Mol(m)
    Chem.RemoveStereochemistry(m)
    m = rdMolStandardize.TautomerEnumerator().Canonicalize(m)
    return Chem.MolToInchiKey(m)[:14]

SM = {
 'quercetina':'Oc1cc(O)c2c(=O)c(O)c(-c3ccc(O)c(O)c3)oc2c1',
 'rutina_like':'OCC1OC(Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O',
 'catequina':'Oc1cc(O)c2c(c1)OC(c1ccc(O)c(O)c1)C(O)C2',
 'galato_metilo':'COC(=O)c1cc(O)c(O)c(O)c1',
 'digaloilo':'O=C(Oc1cc(O)c(O)c(O)c1)c1cc(O)c(O)c(O)c1',
 'trigaloilo':'O=C(OC(=O)c1cc(O)c(O)c(O)c1)c1cc(O)c(O)c(O)c1C(=O)Oc1cc(O)c(O)c(O)c1',
 'tanino_r46':'O=C1Oc2c(O)c(O)cc3c2C(=O)Oc2c(O)c(O)cc(c21)C(=O)Oc1cc(O)c(O)c(O)c1',
 'acido_elagico':'O=c1oc2c(O)c(O)cc3c(=O)oc4c(O)c(O)cc1c4c23',
 'antocianidina':'Oc1cc(O)c2cc(O)c(-c3ccc(O)c(O)c3)[o+]c2c1',
 'cumarina':'O=c1ccc2ccccc2o1',
 'purina_ade':'Nc1ncnc2[nH]cnc12',
 'uracilo':'O=c1cc[nH]c(=O)[nH]1',
 'citosina':'Nc1cc[nH]c(=O)n1',
 'guanina':'Nc1nc2[nH]cnc2c(=O)[nH]1',
 'tetraciclina':'CC1(O)C2CC3C(=C(O)c4c(O)cccc4C3(C)O)C(=O)C2=C(O)C(C(N)=O)=C1O',
 'amida_simple':'CC(=O)Nc1ccccc1',
 'enol_dicetona':'CC(=O)CC(C)=O',
 'cafeina':'Cn1cnc2c1c(=O)n(C)c(=O)n2C',
 'morfina':'CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5',
 'hiperforina_like':'CC(C)=CCC1C(=O)C(CC=C(C)C)C(=O)C(CC=C(C)C)(C(=O)C(C)C)C1=O',
 'resveratrol':'Oc1ccc(C=Cc2cc(O)cc(O)c2)cc1',
 'naringenina':'Oc1ccc(C2CC(=O)c3c(O)cc(O)cc3O2)cc1',
 'curcumina':'COc1cc(C=CC(=O)CC(=O)C=Cc2ccc(O)c(OC)cc2)ccc1O',
 'acido_ursolico':'CC1CCC2(CCC3(C)C(=CC4C5(C)CC(O)C(C)(C)C(C)C5CCC43C)C2C1C)C(=O)O',
 'vancomicina_frag':'O=C(O)C1NC(=O)C(Cc2ccc(O)cc2)NC(=O)C1Cc1ccc(O)c(O)c1',
}
PH = Chem.MolFromSmarts('[OX2H]c1ccccc1')
EN = Chem.MolFromSmarts('[CX3]=[OX1]')
print(f'{"nombre":22s} {"HA":>3s} {"fenol":>5s} {"C=O":>4s} {"t_canon_ms":>10s} {"idemp":>6s} {"claves/50":>9s} {"estado":>22s}')
rows=[]
for n,s in SM.items():
    m = Chem.MolFromSmiles(s)
    if m is None: print(n,'NO PARSEA'); continue
    ha = m.GetNumHeavyAtoms()
    nph = len(m.GetSubstructMatches(PH)); nco = len(m.GetSubstructMatches(EN))
    t0=time.time(); k1 = key(m); t1=(time.time()-t0)*1000
    # idempotencia: canonicalizar la salida otra vez
    te = rdMolStandardize.TautomerEnumerator()
    c1 = te.Canonicalize(Chem.Mol(m)); c2 = te.Canonicalize(Chem.Mol(c1)); c3 = te.Canonicalize(Chem.Mol(c2))
    idem = (Chem.MolToSmiles(c1)==Chem.MolToSmiles(c2)==Chem.MolToSmiles(c3))
    res = te.Enumerate(Chem.Mol(m))
    taut = list(res)[:50]
    ks = set()
    for t in taut:
        try: ks.add(key(t))
        except Exception: pass
    st = str(res.status).split('.')[-1]
    print(f'{n:22s} {ha:3d} {nph:5d} {nco:4d} {t1:10.1f} {str(idem):>6s} {len(ks):9d} {st+" n="+str(len(res)):>22s}')
    rows.append((n,ha,nph,nco,t1,idem,len(ks),st,len(res)))
print()
mal=[r for r in rows if r[6]>1]
print('INESTABLES (>1 clave entre los 50 primeros tautomeros):', [r[0] for r in mal] or 'ninguno')
print('no idempotentes:', [r[0] for r in rows if not r[5]] or 'ninguno')
print('MaxTransformsReached:', [r[0] for r in rows if r[7]!='Completed'] or 'ninguno')
print(f'tiempo medio de una clave: {sum(r[4] for r in rows)/len(rows):.1f} ms ; maximo {max(r[4] for r in rows):.1f} ms')
