"""Connected atom sets from <=2 cuts. Independent of every query/answer."""
from common import *
from numba import njit
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
RDLogger.DisableLog('rdApp.*')

@njit(cache=True)
def root(parent,a):
    while parent[a]!=a:
        parent[a]=parent[parent[a]];a=parent[a]
    return a

@njit(cache=True)
def emit(n,ea,eb,w,cut1,cut2,parent,masks,acc,om,ok,ob,cnt):
    for i in range(n):parent[i]=i;masks[i]=0;acc[i]=0.
    nc=n
    for j in range(len(ea)):
        if j==cut1 or j==cut2:continue
        a=root(parent,ea[j]);b=root(parent,eb[j])
        if a!=b:parent[a]=b;nc-=1
    if nc<2:return cnt
    for i in range(n):
        r=root(parent,i);masks[r]|=np.int64(1)<<i;acc[r]+=w[i]
    for i in range(n):
        if parent[i]==i:
            om[cnt]=acc[i];ok[cnt]=1+(cut2>=0);ob[cnt]=masks[i];cnt+=1
    return cnt

@njit(cache=True)
def enumerate_sets(n,ea,eb,w):
    nb=len(ea);cap=1+2*nb+3*nb*(nb-1)//2
    om=np.empty(cap,np.float64);ok=np.empty(cap,np.int8);ob=np.empty(cap,np.int64)
    om[0]=w.sum();ok[0]=0;ob[0]=(np.int64(1)<<n)-1;cnt=1
    par=np.empty(n,np.int64);masks=np.empty(n,np.int64);acc=np.empty(n,np.float64)
    for i in range(nb):
        cnt=emit(n,ea,eb,w,i,-1,par,masks,acc,om,ok,ob,cnt)
        for j in range(i+1,nb):cnt=emit(n,ea,eb,w,i,j,par,masks,acc,om,ok,ob,cnt)
    return om[:cnt],ok[:cnt],ob[:cnt]

def fragments(smiles):
    m=Chem.MolFromSmiles(smiles)
    if m is None:return dict(supported=False,reason='invalid_smiles')
    # Canonical reconstruction fixes atom labels across equivalent input atom orders.
    canonical=Chem.MolToSmiles(m,canonical=True,isomericSmiles=True)
    m=Chem.MolFromSmiles(canonical)
    info=dict(canonical=canonical,formula=rdMolDescriptors.CalcMolFormula(m),mass=Descriptors.ExactMolWt(m),atoms=m.GetNumAtoms(),bonds=m.GetNumBonds())
    if len(Chem.GetMolFrags(m))!=1:reason='multiple_components'
    elif not 1<=m.GetNumAtoms()<=60 or m.GetNumBonds()>75:reason='size_limit'
    elif any(a.GetFormalCharge()!=0 or a.GetNumRadicalElectrons()!=0 for a in m.GetAtoms()):reason='charged_atom_or_radical'
    else:reason=None
    if reason:return dict(info,supported=False,reason=reason)
    pt=Chem.GetPeriodicTable()
    w=np.array([(pt.GetMassForIsotope(a.GetAtomicNum(),a.GetIsotope()) if a.GetIsotope() else pt.GetMostCommonIsotopeMass(a.GetAtomicNum()))+a.GetTotalNumHs()*H for a in m.GetAtoms()],np.float64)
    assert abs(w.sum()-info['mass'])<3e-6,(smiles,w.sum(),info['mass'])
    ea=np.array([b.GetBeginAtomIdx() for b in m.GetBonds()],np.int64)
    eb=np.array([b.GetEndAtomIdx() for b in m.GetBonds()],np.int64)
    fm,fk,fb=enumerate_sets(len(w),ea,eb,w)
    order=np.lexsort((fk,fb));fm,fk,fb=fm[order],fk[order],fb[order]
    keep=np.r_[True,fb[1:]!=fb[:-1]];fm,fk,fb=fm[keep],fk[keep],fb[keep]
    order=np.lexsort((fb,fm));fm,fk,fb=fm[order],fk[order],fb[order]
    assert len(set(fb.tolist()))==len(fb)
    rng=np.random.default_rng(seed('21077:'+canonical));ix=np.arange(len(fm));part=np.flatnonzero(fk>0);ix[part]=rng.permutation(part)
    return dict(info,supported=True,reason=None,fragment_mass=fm,fragment_cut=fk,fragment_mask=fb,control_mask=fb[ix],whole_mask=int((1<<len(w))-1))

if __name__=='__main__':
    for s in ('CCOC(=O)c1ccccc1','[13CH3]CO','C1CCCCC1','C[N+](C)(C)C'):
        r=fragments(s);print(s,r['supported'],len(r.get('fragment_mass',[])),flush=True)
