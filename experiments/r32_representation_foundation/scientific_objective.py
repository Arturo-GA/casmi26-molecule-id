"""R33 objective: equal weight per spectral view, including ragged masked targets.

The engineering benchmark used a per-peak mean. A long spectrum must not outweigh
a short spectrum in the scientific objective. Each identity contributes two views.
"""
import torch
from torch.nn import functional as F
from training_io import multitask_loss


def equal_query_mean(values,owners,nqueries):
    if not len(values):return values.sum()
    counts=torch.bincount(owners,minlength=nqueries)
    weights=counts[owners].to(values.dtype).reciprocal()
    return (values*weights).sum()/(counts>0).sum()


def r33_loss(out,b,targets):
    n=len(b['conditions']);bi,pi=out['mask_positions'].unbind(-1)
    owner=b['block_sample'][bi];mz=b['peaks'][bi,pi,0];intensity=b['peaks'][bi,pi,1]
    mass=b['hide_mass'][bi,pi]&(mz<1500);inten=b['hide_intensity'][bi,pi]
    terms={}
    if mass.any():
        terms['mass_bin']=equal_query_mean(F.cross_entropy(out['mass_logits'][mass],mz[mass].long(),reduction='none'),owner[mass],n)
        terms['mass_residual']=equal_query_mean(F.smooth_l1_loss(out['mass_residual'][mass],mz[mass]-mz[mass].floor(),reduction='none'),owner[mass],n)
    if inten.any():
        terms['log_intensity']=equal_query_mean(F.smooth_l1_loss(out['log_intensity'][inten],intensity[inten].log().clamp_min(-25)/25,reduction='none'),owner[inten],n)
    _,contrast=multitask_loss(out,b,targets,{},structural=False,masked=False,contrast=True)
    terms.update(contrast)
    assert 'contrast' in terms and len(terms)>=3
    return sum(terms.values()),terms
