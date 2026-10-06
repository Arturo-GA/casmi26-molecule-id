"""Small single-attachment changes; imports RDKit only after offline setup."""
import functools
import math
import numpy as np

def decompose_groups(smiles,virtual_h=True):
    from rdkit import Chem
    m=Chem.MolFromSmiles(smiles)
    if m is None or len(Chem.GetMolFrags(m))!=1 or not 8<=m.GetNumAtoms()<=80 or any(a.GetFormalCharge()!=0 or a.GetAtomicNum()<=1 for a in m.GetAtoms()):return []
    Chem.RemoveStereochemistry(m);n=m.GetNumAtoms();out=set()
    for b in m.GetBonds():
        if b.GetBondType()!=Chem.BondType.SINGLE or b.IsInRing():continue
        try:
            parts=Chem.GetMolFrags(Chem.FragmentOnBonds(m,[b.GetIdx()],addDummies=True,dummyLabels=[(0,0)]),asMols=True,sanitizeFrags=True)
            if len(parts)!=2:continue
            for core,group in [parts,parts[::-1]]:
                nc=sum(a.GetAtomicNum()>1 for a in core.GetAtoms());ng=sum(a.GetAtomicNum()>1 for a in group.GetAtoms())
                if nc>=8 and nc/n>=.7 and 1<=ng<=4:
                    out.add((Chem.MolToSmiles(core),Chem.MolToSmiles(group),nc,ng))
        except Exception:pass
    if virtual_h:
        expanded=Chem.AddHs(m)
        for a in m.GetAtoms():
            hs=[v.GetIdx() for v in expanded.GetAtomWithIdx(a.GetIdx()).GetNeighbors() if v.GetAtomicNum()==1]
            if not hs:continue
            try:
                rw=Chem.RWMol(expanded);rw.ReplaceAtom(hs[0],Chem.Atom(0));core=Chem.RemoveHs(rw.GetMol());Chem.SanitizeMol(core)
                out.add((Chem.MolToSmiles(core),'*[H]',n,0))
            except Exception:pass
    return sorted(out)

def join_group(core_smiles,group_smiles):
    from rdkit import Chem
    core=Chem.MolFromSmiles(core_smiles);group=Chem.MolFromSmiles(group_smiles)
    if core is None or group is None:return None
    combined=Chem.CombineMols(core,group);dummies=[a.GetIdx() for a in combined.GetAtoms() if a.GetAtomicNum()==0]
    if len(dummies)!=2 or any(combined.GetAtomWithIdx(i).GetDegree()!=1 for i in dummies):return None
    neighbors=[combined.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx() for i in dummies]
    try:
        rw=Chem.RWMol(combined);rw.AddBond(neighbors[0],neighbors[1],Chem.BondType.SINGLE)
        for i in sorted(dummies,reverse=True):rw.RemoveAtom(i)
        m=Chem.RemoveHs(rw.GetMol());Chem.SanitizeMol(m);Chem.RemoveStereochemistry(m)
        if m.GetNumAtoms()>80:return None
        return m
    except Exception:return None

class SmallGroupGenerator:
    def __init__(self,groups):
        from rdkit import Chem,RDLogger
        from rdkit.Chem import Descriptors,rdFingerprintGenerator
        from rdkit.Chem.MolStandardize import rdMolStandardize
        RDLogger.DisableLog('rdApp.*');self.canon=rdMolStandardize.TautomerEnumerator()
        entries=[]
        for smi in sorted(set(groups)):
            m=Chem.MolFromSmiles(smi)
            if m is None:continue
            dummy=[a for a in m.GetAtoms() if a.GetAtomicNum()==0]
            ng=sum(a.GetAtomicNum()>1 for a in m.GetAtoms())
            if len(dummy)==1 and dummy[0].GetDegree()==1 and ng<=4:
                entries.append((Descriptors.ExactMolWt(m),smi,ng))
        self.entries=sorted(entries);self.masses=np.array([e[0] for e in self.entries])
        self.fpgen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)

    @functools.lru_cache(maxsize=1024)
    def cores(self,smiles):
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        return [(core,Descriptors.ExactMolWt(Chem.MolFromSmiles(core)),nc) for core,nc in sorted({(r[0],r[2]) for r in decompose_groups(smiles)})]

    @functools.lru_cache(maxsize=4096)
    def fingerprint(self,smiles):
        from rdkit import Chem
        m=Chem.MolFromSmiles(smiles)
        return self.fpgen.GetFingerprint(m) if m is not None else None

    @functools.lru_cache(maxsize=16384)
    def identity(self,smiles):
        from rdkit import Chem
        m=Chem.MolFromSmiles(smiles)
        if m is None:return None,None
        Chem.RemoveStereochemistry(m);m=self.canon.Canonicalize(m)
        return Chem.MolToInchiKey(m).split('-')[0],Chem.MolToSmiles(m)

    def generate(self,reference_smiles,target_mass,ppm=10):
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        if not math.isfinite(target_mass) or target_mass<=0:return []
        tolerance=target_mass*ppm*1e-6;products={}
        for core,mass,nc in self.cores(reference_smiles):
            needed=target_mass-mass
            lo=np.searchsorted(self.masses,needed-tolerance);hi=np.searchsorted(self.masses,needed+tolerance,side='right')
            for gm,group,ng in self.entries[lo:hi]:
                if nc/(nc+ng)<.7:continue
                m=join_group(core,group)
                if m is None:continue
                error=abs(Descriptors.ExactMolWt(m)-target_mass)
                if error>tolerance:continue
                smi=Chem.MolToSmiles(m);products[smi]=error
        return [s for s,e in sorted(products.items(),key=lambda kv:(kv[1],kv[0]))[:128]]

    def augment(self,target_mass,baseline,analogs,pool,best_direct):
        from rdkit import DataStructs
        if best_direct>=.6:return list(baseline),dict(generated=0,inserted=0,skip_direct=True)
        candidates={}
        for key,sim in analogs[:25]:
            idx=pool['index'].get(key)
            if idx is None or sim<=0:continue
            ref=str(pool['smiles'][idx]);fp=self.fingerprint(ref)
            if fp is None:continue
            for smi in self.generate(ref,target_mass):
                product_fp=self.fingerprint(smi)
                score=sim**3*DataStructs.TanimotoSimilarity(fp,product_fp)
                candidates[smi]=max(score,candidates.get(smi,0.))
            if len(candidates)>=2000:
                candidates=dict(sorted(candidates.items(),key=lambda kv:(-kv[1],kv[0]))[:2000])
                break
        seen={self.identity(s)[0] for s in baseline};chosen=[]
        for smi,score in sorted(candidates.items(),key=lambda kv:(-kv[1],kv[0]))[:100]:
            key,canonical=self.identity(smi)
            if key and key not in seen:
                chosen.append(canonical);seen.add(key)
            if len(chosen)==5:break
        output=(list(baseline[:5])+chosen+list(baseline[5:]))[:25]
        assert output[:min(5,len(baseline))]==list(baseline[:5])
        return output,dict(generated=len(candidates),inserted=len(chosen),skip_direct=False)
