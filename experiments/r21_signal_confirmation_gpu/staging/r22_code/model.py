"""Small shared candidate residual. No identity vocabulary or target-derived inputs."""
import hashlib
import numpy as np
import torch
from torch import nn
class Ranker(nn.Module):
    def __init__(self,dim,kind):
        super().__init__();self.kind=kind
        self.net=nn.Linear(dim,1) if kind=='linear' else nn.Sequential(nn.Linear(dim,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,32),nn.GELU(),nn.Dropout(.1),nn.Linear(32,1))
        last=self.net if kind=='linear' else self.net[-1];nn.init.zeros_(last.weight);nn.init.zeros_(last.bias)
    def forward(self,x):return 2*torch.tanh(self.net(x).squeeze(-1))
def features(raw,index,supported,connectivity,scramble=False,seed=22101):
    raw=raw.astype(np.float32).copy()
    if not connectivity:raw[:,:,[2,3,4]]=0
    if scramble:
        for qi,row in enumerate(index):
            for formula in sorted(set(row['formulas'])):
                ids=[j for j,f in enumerate(row['formulas']) if f==formula and supported[qi,j]]
                if len(ids)>1:
                    rng=np.random.default_rng(int(hashlib.sha256((str(seed)+':'+row['molecule_id']+':'+formula).encode()).hexdigest()[:16],16));raw[qi,ids]=raw[qi,rng.permutation(ids)]
    valid=np.array([[j<len(r['smiles']) for j in range(25)] for r in index],bool);count=valid.sum(1)
    raw[~valid]=0;raw[:,:,7]=np.log1p(raw[:,:,7]);raw[:,:,11]/=4
    mean=raw.sum(1,keepdims=True)/np.maximum(1,count[:,None,None]);std=np.sqrt(((raw-mean)**2*valid[:,:,None]).sum(1,keepdims=True)/np.maximum(1,count[:,None,None])+.01)
    centered=(raw-mean)/std;leader=raw-raw[:,:1]
    rank=np.broadcast_to(np.arange(1,26,dtype=np.float32)[None,:],valid.shape);n=np.broadcast_to(np.log1p(count)[:,None]/4,valid.shape)
    x=np.concatenate([raw,centered,leader,(1/(3+rank))[:,:,None],(rank/25)[:,:,None],n[:,:,None],supported[:,:,None].astype(np.float32)],axis=2)
    x[~valid]=0
    return x.astype(np.float32),valid
def order(scores,supported,n,protected=False):
    out=list(range(n))
    if protected:return out
    slots=[i for i in range(n) if supported[i]];chosen=sorted(slots,key=lambda i:(-float(scores[i]),i))
    for to,src in zip(slots,chosen):out[to]=src
    return out
def rr(scores,targets,index,supported):
    result=[]
    for s,t,row,sup in zip(scores,targets,index,supported):
        ranked=order(s,sup,len(row['smiles']),row['protected']);result.append(1/(ranked.index(int(t))+1) if t>=0 else 0.)
    return np.asarray(result)
