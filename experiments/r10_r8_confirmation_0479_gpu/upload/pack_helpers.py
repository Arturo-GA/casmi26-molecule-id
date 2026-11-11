import numpy as np
from rdkit import Chem
V=4
def graph(smiles):
    mol=Chem.MolFromSmiles(smiles);nodes=[];src=[];dst=[];edge=[]
    for a in mol.GetAtoms():
        nodes.append([a.GetAtomicNum(),min(a.GetDegree(),8),max(0,min(6,a.GetFormalCharge()+3)),
                      min(a.GetTotalNumHs(),4),int(a.GetIsAromatic()),int(a.IsInRing()),min(int(a.GetHybridization()),8)])
    types={Chem.BondType.SINGLE:1,Chem.BondType.DOUBLE:2,Chem.BondType.TRIPLE:3,Chem.BondType.AROMATIC:4}
    for b in mol.GetBonds():
        x,y=b.GetBeginAtomIdx(),b.GetEndAtomIdx();attr=[types.get(b.GetBondType(),5),int(b.GetIsConjugated()),int(b.IsInRing())]
        src.extend([x,y]);dst.extend([y,x]);edge.extend([attr,attr])
    return np.array(nodes,np.uint8),np.array(src,np.int16),np.array(dst,np.int16),np.array(edge,np.uint8)
def ce(v,unit):
    if unit!='eV' or v is None:return 0.,0.,0.,0.
    arr=np.asarray(v,dtype=float).reshape(-1);arr=arr[np.isfinite(arr)&(arr>=0)&(arr<=200)]
    if not len(arr):return 0.,0.,0.,0.
    return float(arr.mean()),float(np.ptp(arr)),1.,float(len(arr)>1)

def choose_views(records):
    values=sorted(records.values(),key=lambda r:(-r['quality'][0],-r['quality'][1],r['row']))
    first=values[0];chosen=[first];remaining=values[1:]
    while remaining and len(chosen)<V:
        def diversity(r):
            adduct_new=int(all(r['adduct']!=x['adduct'] for x in chosen))
            gap=min(abs(r['ce'][0]-x['ce'][0]) for x in chosen)
            return adduct_new,gap,r['quality'][0],r['quality'][1],-r['row']
        selected=max(remaining,key=diversity);chosen.append(selected);remaining.remove(selected)
    return chosen
