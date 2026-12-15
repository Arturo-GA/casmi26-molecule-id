"""Version correcta: localizar el anillo A (bencenico fusionado al anillo de pirano/pirona)
y contar sus sustituyentes OH y OMe. Despues aplicar las tres reglas publicadas."""
import sys
sys.path.insert(0,'/tmp/rd0303')
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
def mz(C,H,O): return C*12.0+H*1.00782503+O*15.99491462-0.00054858
IONES={'153':(7,5,4),'167':(8,7,4),'151':(8,7,3)}

def analiza(smi):
    m=Chem.MolFromSmiles(smi)
    if m is None: return None
    ri=m.GetRingInfo(); anillos=[set(r) for r in ri.AtomRings()]
    # anillo C: 6 miembros con exactamente un O en el anillo
    cand=[]
    for r in anillos:
        if len(r)!=6: continue
        ox=[a for a in r if m.GetAtomWithIdx(a).GetSymbol()=='O']
        if len(ox)!=1: continue
        cand.append(r)
    if not cand: return None
    anilloC=cand[0]
    # anillo A: aromatico de 6, fusionado al anillo C (comparte 2 atomos)
    anilloA=None
    for r in anillos:
        if len(r)!=6 or r==anilloC: continue
        if all(m.GetAtomWithIdx(a).GetIsAromatic() for a in r) and len(r & anilloC)==2:
            anilloA=r; break
    if anilloA is None: return None
    noh=nome=0
    for a in anilloA:
        for nb in m.GetAtomWithIdx(a).GetNeighbors():
            if nb.GetIdx() in anilloA or nb.GetSymbol()!='O': continue
            vec=[x for x in nb.GetNeighbors() if x.GetIdx()!=a]
            if nb.GetTotalNumHs()==1 and not vec: noh+=1
            elif any(x.GetSymbol()=='C' and x.GetDegree()==1 for x in vec): nome+=1
    # cetona en el anillo C (C=O exocíclico sobre un atomo del anillo C)
    ket=False
    for a in anilloC:
        at=m.GetAtomWithIdx(a)
        if at.GetSymbol()!='C': continue
        for nb in at.GetNeighbors():
            if nb.GetSymbol()=='O' and nb.GetIdx() not in anilloC and \
               m.GetBondBetweenAtoms(a,nb.GetIdx()).GetBondTypeAsDouble()==2.0: ket=True
    return noh,nome,ket

CASOS={
 'quercetina (flavonol)':'Oc1cc(O)c2c(=O)c(O)c(-c3ccc(O)c(O)c3)oc2c1',
 'apigenina (flavona)':'Oc1ccc(-c2cc(=O)c3c(O)cc(O)cc3o2)cc1',
 'naringenina (flavanona)':'Oc1ccc(C2CC(=O)c3c(O)cc(O)cc3O2)cc1',
 'genisteina (isoflavona)':'Oc1ccc(-c2coc3cc(O)cc(O)c3c2=O)cc1',
 'catequina (flavanol)':'Oc1cc(O)c2c(c1)OC(c1ccc(O)c(O)c1)C(O)C2',
 'genkwanina (OMe en A)':'COc1cc(O)c2c(=O)cc(-c3ccc(O)cc3)oc2c1',
 'sakuranetina (flavanona OMe)':'COc1cc(O)c2c(c1)OC(c1ccc(O)cc1)CC2=O',
 'rhamnetina (flavonol OMe)':'COc1cc(O)c2c(=O)c(O)c(-c3ccc(O)c(O)c3)oc2c1',
}
print('masas exactas:', {k:f'{mz(*v):.4f}' for k,v in IONES.items()})
print(f'\n{"compuesto":30s} {"OH(A)":>6s} {"OMe(A)":>7s} {"cetona":>7s} {"ion esperado":>13s}')
for n,s in CASOS.items():
    r=analiza(s)
    if r is None: print(f'{n:30s} {"no reconocido":>35s}'); continue
    noh,nome,ket=r
    if nome>=1 and noh>=1 and ket: esp='167,0339'
    elif noh>=2 and ket: esp='153,0182'
    elif noh>=2 and not ket: esp='151,0390'
    else: esp='-'
    print(f'{n:30s} {noh:6d} {nome:7d} {str(ket):>7s} {esp:>13s}')
