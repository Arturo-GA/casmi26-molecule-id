import sys,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commonf import *
import runtimee as e
import numpy as np,torch
from torch.nn import functional as F

def load():
    _,spectra,contract,encoder,old_heads,tail=e.load()
    base=old_heads['pair_unfrozen'];teacher=copy.deepcopy(base).eval().requires_grad_(False)
    heads={n:copy.deepcopy(base).eval().requires_grad_(True) for n in NEW_ARMS}
    tails={n:copy.deepcopy(tail) for n in NEW_ARMS}
    del old_heads,base,tail
    return c.read(R/'config.json'),spectra,contract,encoder,teacher,heads,tails

class ReplayCache(e.Cache):
    def __init__(self):
        self.x=np.load(R/'cache_prefix.npy',mmap_mode='r');self.offsets=np.load(R/'cache_offsets.npy')
        self.rep=np.load(R/'cache_representation.npy',mmap_mode='r');self.z=np.load(R/'cache_logits.npy',mmap_mode='r')

def inputs():
    data={name:np.load(R/(name+'.npy')) for name in ('replay_identity','replay_queries','replay_cache','replay_candidates','replay_positive','replay_sequence','replay_bounds')}
    data['teacher_scores']=np.load(R/'teacher_scores.npy')
    return data

def optimizers(heads,tails,cfg):
    return {name:torch.optim.AdamW([dict(params=list(heads[name].parameters()),lr=cfg['head_lr']),
        dict(params=list(tails[name].layer.parameters()),lr=cfg['encoder_lr'])],weight_decay=cfg['weight_decay'],foreach=False) for name in NEW_ARMS}

def multiview_scores(head,fp,rep,z,views=2):
    assert len(rep)%views==0
    f=e.features(rep,z,np.repeat(np.arange(len(rep)//views),views))
    base=torch.einsum('bd,bkd->bk',f['logits'].double(),fp.double())
    return head(fp,f['global_mean'],f['globals'],f['logits'],base)[0]

def step(heads,tails,opts,pair_cache,replay_cache,pair_data,replay_data,contract,pair_ids,replay_ids,cfg,audit=False):
    ident=pair_data['pair_identity'][pair_ids];indices=pair_data['pair_cache'][pair_ids].reshape(-1)
    px,pm,pr,pz=pair_cache.get(indices)
    pc=np.repeat(ident[:,None,:],2,axis=1).reshape(-1,2)
    pfp=torch.tensor(np.unpackbits(contract.fp[pc],axis=-1).astype(np.float32),device='cuda')
    pp=torch.tensor(np.tile([0,1],len(pair_ids)),device='cuda')
    ix=replay_data['replay_cache'][replay_ids].reshape(-1);gx,gm,gr,gz=replay_cache.get(ix)
    cand=replay_data['replay_candidates'][replay_ids];valid=cand>=0
    assert (contract.role[pc]==0).all() and (contract.role[cand[valid]]==0).all()
    target=replay_data['replay_positive'][replay_ids]
    assert np.array_equal(cand[np.arange(len(cand)),target],replay_data['replay_identity'][replay_ids])
    gfp=torch.tensor(np.unpackbits(contract.fp[np.maximum(cand,0)],axis=-1).astype(np.float32),device='cuda')
    mask=torch.tensor(valid,device='cuda');target=torch.tensor(target,device='cuda')
    teacher=torch.tensor(replay_data['teacher_scores'][replay_ids],device='cuda')
    teacher_prob=(teacher/cfg['temperature']).masked_fill(~mask,-1e9).softmax(-1)
    results={}
    for name in NEW_ARMS:
        head,tail=heads[name],tails[name];opts[name].zero_grad(set_to_none=True)
        rep,z=tail(px,pm,contract);pair_score=e.head_score(head,pfp,rep,z)
        pair_loss=F.cross_entropy(pair_score/cfg['temperature'],pp)
        drift=F.mse_loss(z[:,contract.fp_active],pz[:,contract.fp_active])
        rr,rz=tail(gx,gm,contract);gen_score=multiview_scores(head,gfp,rr,rz)
        gen_scaled=(gen_score/cfg['temperature']).masked_fill(~mask,-1e9)
        gen_loss=F.cross_entropy(gen_scaled,target)
        kl=F.kl_div(gen_scaled.log_softmax(-1),teacher_prob,reduction='batchmean')
        loss=cfg['ranking_weight']*pair_loss+cfg['distillation_weight']*drift+cfg['replay_weight']*gen_loss
        if name=='replay_kd':loss=loss+cfg['teacher_kl_weight']*kl
        assert torch.isfinite(loss);loss.backward()
        grad=float(torch.stack([p.grad.norm() for p in tail.layer.parameters() if p.grad is not None]).norm())
        if audit:
            assert grad>0
            assert all(p.grad is None for p in list(tail.norm.parameters())+list(tail.fingerprint.parameters()))
        norm=torch.nn.utils.clip_grad_norm_(list(head.parameters())+list(tail.layer.parameters()),cfg['clip_norm'],error_if_nonfinite=True)
        opts[name].step()
        results[name]=dict(pair_ranking_loss=float(pair_loss.detach()),replay_ranking_loss=float(gen_loss.detach()),
            teacher_kl=float(kl.detach()),logit_drift=float(drift.detach()),loss=float(loss.detach()),
            gradient_norm=float(norm),encoder_gradient_norm=grad)
    return results
