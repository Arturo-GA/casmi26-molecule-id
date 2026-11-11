"""NumPy-only data access plus Torch losses. No source identifiers enter the model."""
from pathlib import Path
import json
import numpy as np
import torch
from torch.nn import functional as F
from foundation_model import make_blocks


class TrainingData:
    def __init__(self, root):
        self.root=Path(root)
        self.arrays={k:np.load(self.root/f'{k}.npy',mmap_mode='r') for k in
            ['spectra','offsets','conditions','adduct','instrument','molecule','role','fingerprints_train','properties_train']}
        self.stats=json.loads((self.root/'fit_statistics.json').read_text())
        self.lengths=np.diff(self.arrays['offsets']).astype(np.int64)
        self.fit=np.flatnonzero(self.arrays['role']==0)
        self.development=np.flatnonzero(self.arrays['role']==1)
        assert set(np.unique(self.arrays['role']))=={0,1}

    def spectra(self, rows):
        o=self.arrays['offsets'];p=self.arrays['spectra']
        return [np.array(p[o[r]:o[r+1]],copy=True) for r in rows]

    def batch(self,rows,device='cpu',masked=False,seed=0,require_fit=False):
        rows=np.asarray(rows,np.int64)
        if require_fit:assert (self.arrays['role'][rows]==0).all()
        spectra=self.spectra(rows);masks=None
        if masked:
            rng=np.random.default_rng(seed);masks=[]
            for x in spectra:
                h=np.zeros((len(x),2),bool)
                valid=np.flatnonzero(x[:,0]<1500)
                if len(valid):h[rng.choice(valid,max(1,int(.15*len(valid))),replace=False),0]=True
                h[rng.choice(len(x),max(1,int(.15*len(x))),replace=False),1]=True
                masks.append(h)
        b=make_blocks(spectra,self.arrays['conditions'][rows],self.arrays['adduct'][rows],
                      self.arrays['instrument'][rows],device=device,hidden_masks=masks,layout_seed=seed)
        mol=np.asarray(self.arrays['molecule'][rows],np.int64)
        fp=np.unpackbits(self.arrays['fingerprints_train'][mol],axis=1).astype(np.float32)
        props=np.log1p(self.arrays['properties_train'][mol])
        props=(props-np.array(self.stats['property_mean']))/np.array(self.stats['property_std'])
        targets={'fingerprint':torch.tensor(fp,device=device),'properties':torch.tensor(props,dtype=torch.float32,device=device),
                 'molecule':torch.tensor(mol,device=device)}
        return b,targets


class IdentityEpochSampler:
    """One view per fit identity per epoch, rotated over every retained view.

    Epoch means a complete identity traversal, NOT a full traversal of all spectra.
    No replacement, no development rows. The cursor makes exact resumption possible.
    """
    def __init__(self,data,seed=32033):
        self.seed=seed;self.epoch=0;self.cursor=0
        rows=data.fit;mols=np.asarray(data.arrays['molecule'][rows])
        order=np.argsort(mols,kind='stable');self.rows=rows[order]
        _,self.starts,self.counts=np.unique(mols[order],return_index=True,return_counts=True)
        self.n=len(self.starts);self._order=None

    def start_epoch(self,epoch):
        self.epoch=int(epoch);self.cursor=0
        self._order=np.random.default_rng(self.seed+epoch).permutation(self.n)

    def take(self,n):
        if self._order is None:self.start_epoch(self.epoch)
        groups=self._order[self.cursor:min(self.n,self.cursor+n)];self.cursor+=len(groups)
        # Fixed group phase avoids all identities starting at the first acquisition.
        phase=(groups*2654435761+self.seed+self.epoch)%self.counts[groups]
        return self.rows[self.starts[groups]+phase]

    def state_dict(self):return dict(seed=self.seed,epoch=self.epoch,cursor=self.cursor,n=self.n)

    def load_state_dict(self,s):
        assert s['seed']==self.seed and s['n']==self.n
        self.start_epoch(s['epoch']);self.cursor=s['cursor'];assert 0<=self.cursor<=self.n


def multitask_loss(out,b,t,stats,structural=True,masked=True,contrast=False):
    """Smoke-test objective; scientific weights are frozen separately before R33."""
    terms={};device=out['representation'].device
    if structural:
        frequency=torch.tensor(stats['fingerprint_frequency'],device=device,dtype=torch.float32)
        positive_weight=((1-frequency)/(frequency+1e-4)).sqrt().clamp(1,15)
        terms['fingerprint']=F.binary_cross_entropy_with_logits(out['fingerprint_logits'],t['fingerprint'],pos_weight=positive_weight)
        active=torch.tensor(stats['property_active'],device=device,dtype=torch.bool)
        terms['properties']=F.smooth_l1_loss(out['property_values'][:,active],t['properties'][:,active])
    if masked and len(out['mask_positions']):
        bi,pi=out['mask_positions'].unbind(-1);mz=b['peaks'][bi,pi,0];it=b['peaks'][bi,pi,1]
        mass=b['hide_mass'][bi,pi]&(mz<1500);inten=b['hide_intensity'][bi,pi]
        if mass.any():
            terms['mass_bin']=F.cross_entropy(out['mass_logits'][mass],mz[mass].long())
            terms['mass_residual']=F.smooth_l1_loss(out['mass_residual'][mass],mz[mass]-mz[mass].floor())
        if inten.any():terms['log_intensity']=F.smooth_l1_loss(out['log_intensity'][inten],it[inten].log().clamp_min(-25)/25)
    if contrast:
        z=out['embedding'];sim=z@z.T/.1;eye=torch.eye(len(z),device=device,dtype=torch.bool)
        positive=(t['molecule'][:,None]==t['molecule'][None,:])&~eye
        valid=positive.any(1)
        if valid.any():
            logp=F.log_softmax(sim.masked_fill(eye,-1e9),dim=1)
            terms['contrast']=(-(logp*positive).sum(1)/positive.sum(1).clamp_min(1))[valid].mean()
    assert terms
    return sum(terms.values()),terms
