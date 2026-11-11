import sys,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commone import *
import runtimec as r
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

class Tail(nn.Module):
    def __init__(self,encoder):
        super().__init__()
        self.layer=copy.deepcopy(encoder.global_.layers[-1]);self.norm=copy.deepcopy(encoder.global_.norm)
        self.fingerprint=copy.deepcopy(encoder.fingerprint)
        self.requires_grad_(False);self.layer.requires_grad_(True);self.eval()

    def forward(self,x,padding,contract):
        representation=self.norm(self.layer(x,src_key_padding_mask=padding))[:,0]
        weighted=torch.where(contract.fp_active,self.fingerprint(representation),contract.prior+contract.weight.log())
        return representation,weighted-contract.weight.log()

def load():
    _,data,contract,encoder,unused=r.a.load()
    torch.backends.mha.set_fastpath_enabled(False)
    cfg=c.read(E/'config.json');base=unused['global'];del unused
    assert c.sha(A/'models/global_step2400.pt')==cfg['head_sha256']
    base.load_state_dict(torch.load(A/'models/global_step2400.pt',map_location='cpu',weights_only=False)['model'])
    heads={name:copy.deepcopy(base).eval().requires_grad_(True) for name in ARMS}
    tail=Tail(encoder).cuda();del base
    return cfg,data,contract,encoder,heads,tail

@torch.no_grad()
def prefix_forward(encoder,batch,contract):
    seen=[]
    def capture(module,args,kwargs):seen.append(args[0].detach())
    hook=encoder.global_.layers[-1].register_forward_pre_hook(capture,with_kwargs=True)
    try:out=encoder(batch,decode_masked=False)
    finally:hook.remove()
    assert len(seen)==1
    prefix=[seen[0][i,:int(n)+1].clone() for i,n in enumerate(batch['block_counts'])]
    _,z,_=contract.outputs(out)
    return prefix,out['representation'],z

def padded(prefix):
    lengths=torch.tensor([len(x) for x in prefix],device='cuda')
    x=pad_sequence(prefix,batch_first=True)
    return x,torch.arange(x.shape[1],device='cuda')[None,:]>=lengths[:,None]

class Cache:
    def __init__(self):
        self.x=np.load(E/'cache_prefix.npy',mmap_mode='r');self.offsets=np.load(E/'cache_offsets.npy')
        self.rep=np.load(E/'cache_representation.npy',mmap_mode='r');self.z=np.load(E/'cache_logits.npy',mmap_mode='r')
    def get(self,indices):
        prefix=[torch.tensor(np.array(self.x[self.offsets[i]:self.offsets[i+1]],copy=True),device='cuda') for i in indices]
        x,mask=padded(prefix)
        rep=torch.tensor(np.array(self.rep[indices],copy=True),device='cuda')
        z=torch.tensor(np.array(self.z[indices],copy=True),device='cuda')
        return x,mask,rep,z

def inputs():
    return {name:np.load(E/(name+'.npy')) for name in ('pair_identity','pair_cache','ordinary_candidates','ordinary_positive','train_sequence','train_bounds')}

def optimizers(heads,tail,cfg):
    opts={}
    for name,h in heads.items():
        groups=[dict(params=list(h.parameters()),lr=cfg['head_lr'])]
        if name=='pair_unfrozen':groups.append(dict(params=list(tail.layer.parameters()),lr=cfg['encoder_lr']))
        opts[name]=torch.optim.AdamW(groups,weight_decay=cfg['weight_decay'],foreach=False)
    return opts

def head_score(head,fp,representation,z):
    base=torch.einsum('bd,bkd->bk',z.double(),fp.double())
    return head(fp,representation,[v[None,:] for v in representation],z,base)[0]

def step(heads,tail,opts,cache,data,contract,pair_ids,cfg,audit=False):
    identity=data['pair_identity'][pair_ids];indices=data['pair_cache'][pair_ids].reshape(-1)
    x,padding,original_rep,original_z=cache.get(indices)
    pair_cand=np.repeat(identity[:,None,:],2,axis=1).reshape(-1,2)
    ordinary=data['ordinary_candidates'][pair_ids].reshape(-1,data['ordinary_candidates'].shape[-1])
    candidates={'ordinary':ordinary,'pair_frozen':pair_cand,'pair_unfrozen':pair_cand}
    pos={'ordinary':data['ordinary_positive'][pair_ids].reshape(-1),
         'pair_frozen':np.tile([0,1],len(pair_ids)),'pair_unfrozen':np.tile([0,1],len(pair_ids))}
    results={}
    for name,head in heads.items():
        opts[name].zero_grad(set_to_none=True)
        if name=='pair_unfrozen':rep,z=tail(x,padding,contract)
        else:rep,z=original_rep,original_z
        cand=candidates[name];valid=cand>=0;assert (contract.role[cand[valid]]==0).all()
        assert np.array_equal(cand[np.arange(len(cand)),pos[name]],identity.reshape(-1))
        fp=torch.tensor(np.unpackbits(contract.fp[np.maximum(cand,0)],axis=-1).astype(np.float32),device='cuda')
        scores=head_score(head,fp,rep,z)
        rank=F.cross_entropy((scores/cfg['temperature']).masked_fill(~torch.tensor(valid,device='cuda'),-1e9),torch.tensor(pos[name],device='cuda'))
        drift=F.mse_loss(z[:,contract.fp_active],original_z[:,contract.fp_active])
        loss=cfg['ranking_weight']*rank+cfg['distillation_weight']*drift
        assert torch.isfinite(loss);loss.backward()
        encoder_grad=None
        params=list(head.parameters())
        if name=='pair_unfrozen':
            encoder_grad=float(torch.stack([p.grad.norm() for p in tail.layer.parameters() if p.grad is not None]).norm())
            params+=list(tail.layer.parameters())
            if audit:
                assert encoder_grad>0
                assert all(p.grad is None for p in list(tail.norm.parameters())+list(tail.fingerprint.parameters()))
        norm=torch.nn.utils.clip_grad_norm_(params,cfg['clip_norm'],error_if_nonfinite=True)
        opts[name].step()
        results[name]=dict(ranking_loss=float(rank.detach()),logit_drift=float(drift.detach()),loss=float(loss.detach()),
                           gradient_norm=float(norm),encoder_gradient_norm=encoder_grad)
    return results

@torch.no_grad()
def features(rep,z,owners):
    means=[];globals_=[];logits=[]
    for i in np.unique(owners):
        ix=torch.tensor(np.flatnonzero(owners==i),device='cuda');v=rep[ix]
        globals_.append(v);means.append(v.mean(0));logits.append(z[ix].mean(0))
    return dict(global_mean=torch.stack(means),globals=globals_,logits=torch.stack(logits))

