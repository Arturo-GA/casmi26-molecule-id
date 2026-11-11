"""Fixed development evaluation. Returns per-identity means and collapse diagnostics."""
from r33_common import *
import numpy as np
import torch
from torch.nn import functional as F
TERMS=['mass_bin','mass_residual','log_intensity','contrast']

def model_hash(model):
    h=hashlib.sha256()
    for key,value in model.state_dict().items():h.update(key.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def query_mean(values,owner,n):
    membership=F.one_hot(owner,n).to(values.dtype)
    count=membership.sum(0)
    assert (count>0).all()
    return membership.T@values/count

def per_query(out,b,targets):
    n=len(b['conditions']);bi,pi=out['mask_positions'].unbind(-1);owner=b['block_sample'][bi]
    mass=b['hide_mass'][bi,pi]&(b['peaks'][bi,pi,0]<1500);inten=b['hide_intensity'][bi,pi]
    mz=b['peaks'][bi,pi,0];it=b['peaks'][bi,pi,1]
    first=query_mean(F.cross_entropy(out['mass_logits'][mass],mz[mass].long(),reduction='none'),owner[mass],n)
    second=query_mean(F.smooth_l1_loss(out['mass_residual'][mass],mz[mass]-mz[mass].floor(),reduction='none'),owner[mass],n)
    third=query_mean(F.smooth_l1_loss(out['log_intensity'][inten],it[inten].log().clamp_min(-25)/25,reduction='none'),owner[inten],n)
    z=out['embedding'];eye=torch.eye(n,device=z.device,dtype=torch.bool)
    positives=(targets['molecule'][:,None]==targets['molecule'][None,:])&~eye
    assert (positives.sum(1)>0).all()
    logp=F.log_softmax((z@z.T/.1).masked_fill(eye,-1e9),dim=1)
    fourth=-(logp*positives).sum(1)/positives.sum(1)
    return torch.stack([first,second,third,fourth],-1)

def identity_summary(values,molecules,select):
    x=values[select];ids=molecules[select]
    if not len(ids):return None
    unique,inverse,count=np.unique(ids,return_inverse=True,return_counts=True)
    sums=np.zeros((len(unique),x.shape[1]));np.add.at(sums,inverse,x)
    means=(sums/count[:,None]).mean(0)
    return dict(identities=len(unique),views=len(ids),values=means.tolist())

@torch.no_grad()
def evaluate(model,control,data,pairs,bounds,folder,label,groups,prior):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    output=folder/f'{label}.json';mh=model_hash(model);ch=model_hash(control)
    if output.exists():
        old=read(output);assert old['model_sha256']==mh and old['control_sha256']==ch
        return old
    start=time.monotonic();model.eval();control.eval();all_values=[];embeddings=[];rows_all=[]
    logprior=torch.tensor(np.log(prior),device='cuda',dtype=torch.float32)
    for batch_i,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):
        rows=pairs[lo:hi].reshape(-1);assert (data.arrays['role'][rows]==1).all()
        b,t=data.batch(rows,device='cuda',masked=True,seed=330000+batch_i)
        a=model(b,decode_masked=True);c=control(b,decode_masked=True)
        av=per_query(a,b,t);cv=per_query(c,b,t)
        bi,pi=a['mask_positions'].unbind(-1);mass=b['hide_mass'][bi,pi]&(b['peaks'][bi,pi,0]<1500)
        base=query_mean(-logprior[b['peaks'][bi[mass],pi[mass],0].long()],b['block_sample'][bi[mass]],len(rows))
        values=torch.cat([av,cv,base[:,None]],1);assert torch.isfinite(values).all()
        all_values.append(values.cpu().numpy());embeddings.append(a['embedding'].cpu().numpy());rows_all.extend(rows.tolist())
    values=np.concatenate(all_values);embedding=np.concatenate(embeddings);rows=np.array(rows_all)
    molecules=np.array(data.arrays['molecule'][rows]);rare=np.array([groups[str(i)]['rare'] for i in molecules])
    close=np.array([groups[str(i)]['close'] for i in molecules]);cond=data.arrays['conditions'][rows]
    strata={'all':np.ones(len(rows),bool),'rare':rare,'common':~rare,'close_isomer':close,'other':~close,
            'timsTOF':data.arrays['instrument'][rows]==1,'other_instrument':data.arrays['instrument'][rows]!=1,
            'energy_known':cond[:,3]>0,'energy_missing':cond[:,3]==0}
    for ad in range(10):strata[f'adduct_{ad}']=data.arrays['adduct'][rows]==ad
    for z in [5,14,15,34,53]:strata[f'element_{z}']=np.array([str(z) in groups[str(i)]['elements'].split(',') for i in molecules])
    summaries={name:identity_summary(values,molecules,select) for name,select in strata.items()}
    pairs_embedding=embedding.reshape(-1,2,256);cosine=(pairs_embedding[:,0]*pairs_embedding[:,1]).sum(1)
    real=pairs[:,0]!=pairs[:,1]
    result=dict(status='EVALUATED_DEVELOPMENT',utc=utc(),label=label,seconds=time.monotonic()-start,
        model_sha256=mh,control_sha256=ch,columns=['main_'+k for k in TERMS]+['acquisition_'+k for k in TERMS]+['global_mass_prior'],
        strata=summaries,embedding_mean_coordinate_std=float(embedding.std(0).mean()),
        real_pairs=int(real.sum()),same_record_pairs=int((~real).sum()),
        cosine_real_pairs=float(cosine[real].mean()) if real.any() else None,
        cosine_same_record=float(cosine[~real].mean()) if (~real).any() else None,
        confirmation_access=False,not_a_structure_identification_score=True)
    np.savez_compressed(folder/f'{label}_per_query.npz',rows=rows,molecules=molecules,values=values,embeddings=embedding)
    save(output,result);model.train();control.train();return result
