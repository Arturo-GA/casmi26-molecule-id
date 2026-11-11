"""Candidate-only ions and features; frozen R21 connected-set enumeration."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
sys.path.append(str(ROOT/'experiments/r21_connected_evidence'))
from graph_fragments import fragments
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
GEN=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=1024,includeChirality=False)
ELEMENTS=[6,7,8,9,15,16,17,35,53,5,14,34]
PROTON=1.007276466621
DESC=['mass_kDa','mass_ratio','atom_fraction60','atom_fraction','cuts_half','hydrogen_shift_thirds','H_fraction80','aromatic_fraction','ring_fraction','isotope_fraction']+[f'element_{z}_fraction' for z in ELEMENTS]+['boundary_single','boundary_double','boundary_triple','boundary_aromatic']
def candidate(smiles):
    f=fragments(smiles)
    if not f['supported']:return f
    m=Chem.MolFromSmiles(f['canonical']);ao=rdFingerprintGenerator.AdditionalOutput();ao.AllocateAtomToBits()
    fp=GEN.GetFingerprint(m,additionalOutput=ao);mfp=np.zeros(1024,np.uint8);DataStructs.ConvertToNumpyArray(fp,mfp)
    atombits=ao.GetAtomToBits();ap=np.zeros((m.GetNumAtoms(),256),np.uint8)
    for i,bits in enumerate(atombits):ap[i,np.array(bits,dtype=int)%256]=1
    ap=np.packbits(ap,axis=1);hydrogen=np.array([a.GetTotalNumHs() for a in m.GetAtoms()],float)
    atomic=np.array([a.GetAtomicNum() for a in m.GetAtoms()]);aromatic=np.array([a.GetIsAromatic() for a in m.GetAtoms()]);ring=np.array([a.IsInRing() for a in m.GetAtoms()]);isotope=np.array([a.GetIsotope()>0 for a in m.GetAtoms()])
    bonds=[(b.GetBeginAtomIdx(),b.GetEndAtomIdx(),3 if b.GetIsAromatic() else min(2,int(b.GetBondTypeAsDouble())-1)) for b in m.GetBonds()]
    options={};mask_atoms={}
    for mass,cuts,mask in zip(f['fragment_mass'],f['fragment_cut'],f['fragment_mask']):
        mask=int(mask);atoms=[i for i in range(m.GetNumAtoms()) if mask&(1<<i)];mask_atoms[mask]=atoms
        for dh in range(-2,4):
            if hydrogen[atoms].sum()+dh<0:continue
            ion=float(mass+dh*H+PROTON)
            if not 10<=ion<f['mass']+PROTON-1.5:continue
            key=round(ion,5);order=(int(cuts),abs(dh),mask,dh)
            if key not in options or order<options[key][0]:options[key]=(order,ion,mask,int(cuts),dh)
    values=sorted(options.values(),key=lambda x:(x[3],abs(x[4]),h(round(x[1],5))))[:512]
    values.sort(key=lambda x:x[1]);features={};ion_fp=[];desc=[];masses=[]
    for order,mass,mask,cuts,dh in values:
        if mask not in features:
            ix=mask_atoms[mask];boundary=np.zeros(4)
            for a,b,kind in bonds:
                if bool(mask&(1<<a))!=bool(mask&(1<<b)):boundary[kind]+=1
            features[mask]=(np.bitwise_or.reduce(ap[ix],axis=0),np.array([len(ix)/60,len(ix)/m.GetNumAtoms(),hydrogen[ix].sum()/80,
                aromatic[ix].mean(),ring[ix].mean(),isotope[ix].mean()]+[(atomic[ix]==z).sum()/60 for z in ELEMENTS]+(boundary/4).tolist(),np.float32))
        bits,z=features[mask]
        # z: atom fraction, molecular fraction, H, aromatic/ring/isotope, elements, boundary.
        x=np.r_[mass/1000,mass/f['mass'],z[:2],cuts/2,dh/3,z[2:]].astype(np.float32)
        assert len(x)==len(DESC)
        ion_fp.append(bits);desc.append(x);masses.append(mass)
    if not values:return dict(supported=False,reason='no_ions')
    return dict(supported=True,canonical=f['canonical'],molecular_fp=np.packbits(mfp),ion_fp=np.stack(ion_fp),descriptors=np.stack(desc),mass=np.array(masses),
        theoretical_ions=len(options),retained_ions=len(values),parent_mass=f['mass'],atoms=m.GetNumAtoms())

def clean(mz,it,precursor):
    mz=np.asarray(mz,float);it=np.asarray(it,float);valid=np.isfinite(mz)&np.isfinite(it)&(mz>=10)&(mz<precursor-1.5)&(it>0)
    mz,it=mz[valid],it[valid]
    if not len(mz):return np.empty(0)
    x,inv=np.unique(mz,return_inverse=True);y=np.bincount(inv,weights=it);return x[y>=.001*y.max()]

def matches(ions,observed):
    labels=np.zeros(len(ions),np.uint8);matched=0
    for mass in observed:
        pos=int(np.searchsorted(ions,mass));choices=[i for i in (pos-1,pos) if 0<=i<len(ions)]
        if not choices:continue
        best=min(choices,key=lambda i:(abs(ions[i]-mass),i))
        if abs(ions[best]-mass)<=max(.005,5e-6*max(mass,ions[best])):labels[best]=1;matched+=1
    return labels,matched/max(1,len(observed))
