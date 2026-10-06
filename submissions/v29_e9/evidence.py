"""E9: bounded one/two-bond fragmentation evidence; no learned or NIST inputs."""
from functools import lru_cache
import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

@lru_cache(maxsize=4096)
def fragments(smiles):
    from casmi import frag
    mol=Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumHeavyAtoms()>80 or mol.GetNumBonds()>85:
        return None
    graph=frag.mol_graph(smiles)
    if graph is None:return None
    w,bonds=graph
    one=frag.fragment_masses(w,bonds,1,20000)
    two=frag.fragment_masses(w,bonds,2,20000)
    return one,two

def match(masses,peaks,delta):
    from casmi.frag import H_MASS
    hit=np.zeros(len(peaks),bool)
    for h in range(-2,4):
        target=peaks-delta-h*H_MASS
        j=np.searchsorted(masses,target)
        tol=np.maximum(.005,peaks*5e-6)
        for offset in [0,-1]:
            ix=np.clip(j+offset,0,len(masses)-1)
            hit |= np.abs(masses[ix]-target)<=tol
    return hit

def evidence(smiles,spectra):
    from casmi.frag import ion_deltas
    fs=fragments(smiles)
    if fs is None:return None
    values=[];weights=[]
    for s in spectra[:16]:
        # Keep charge/adduct interpretation deliberately narrow in this first test.
        if s['adduct'] not in ('[M+H]+','[M-H]-'):continue
        mz=np.asarray(s['mz'],float);it=np.asarray(s['it'],float)
        good=np.isfinite(mz)&np.isfinite(it)&(it>0)&(mz>10)&(mz<float(s['prec'])-1.5)
        mz,it=mz[good],it[good]
        if len(it)<5:continue
        keep=np.argsort(-it,kind='stable')[:128];mz,it=mz[keep],it[keep]
        one=np.zeros(len(mz),bool);two=one.copy()
        for delta in ion_deltas(s['adduct']):
            one |= match(fs[0],mz,delta);two |= match(fs[1],mz,delta)
        score=float(np.sum(it*np.where(one,1.,np.where(two,.6,0.)))/it.sum())
        values.append(score);weights.append(1.)
    return float(np.average(values,weights=weights)) if values else None

def rerank(smis,spectra,lib_max,force=False):
    """Only permute existing top10 same-formula candidates; retain library anchors."""
    if lib_max>=.9 and not force:return list(smis),dict(reason='strong_library')
    top=list(smis[:10]);groups={};e={}
    for i,s in enumerate(top):
        m=Chem.MolFromSmiles(s)
        if m is not None:groups.setdefault(CalcMolFormula(m),[]).append(i)
    order=list(range(len(top)));changed=0
    for formula,idx in groups.items():
        if len(idx)<2:continue
        for i in idx:e[i]=evidence(top[i],spectra)
        if any(e[i] is None for i in idx):continue
        if max(e[i] for i in idx)-min(e[i] for i in idx)<.05:continue
        # Fixed small weight; at most two original top10 positions can be crossed.
        lo=min(e[i] for i in idx);hi=max(e[i] for i in idx)
        rankscore={i:1-i/9+.20*(e[i]-lo)/(hi-lo) for i in idx}
        new=sorted(idx,key=lambda i:(-rankscore[i],i))
        for slot,source in zip(idx,new):order[slot]=source
        changed+=int(new!=idx)
    result=[top[i] for i in order]+list(smis[10:])
    return result,dict(reason='scored',groups_changed=changed,scores={str(i):v for i,v in e.items()})
