"""Equal-capacity fragment/complement correspondence experiment."""
import torch
from torch import nn

ARMS=('FULL','BAG','PERM')

def masked_statistics(values,mask):
    weights=mask.unsqueeze(-1).to(values.dtype)
    mean=(values*weights).sum(1)/weights.sum(1).clamp_min(1)
    maximum=values.masked_fill(~mask.unsqueeze(-1),-torch.inf).amax(1)
    maximum=torch.where(mask.any(1,keepdim=True),maximum,torch.zeros_like(maximum))
    return mean,maximum

class FragmentComplementJudge(nn.Module):
    """F32,C32,Obs12. Only the 32-D relation changes between arms.

    C never receives the observation vector: otherwise BAG could retain the
    observation-to-complement assignment through a different feature channel.
    """
    def __init__(self):
        super().__init__()
        self.fragment=nn.Sequential(nn.Linear(44,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU())
        self.complement=nn.Sequential(nn.Linear(32,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU())
        self.score=nn.Sequential(nn.Linear(160,64),nn.ReLU(),nn.Linear(64,1))

    def representation(self,x,mask,arm,permutation=None):
        if arm not in ARMS:raise ValueError('Unknown fixed experimental arm')
        if x.ndim!=3 or x.shape[-1]!=76 or mask.shape!=x.shape[:2]:
            raise ValueError('Expected X[examples,tokens,76] and mask[examples,tokens]')
        f=self.fragment(torch.cat((x[...,:32],x[...,64:76]),dim=-1))
        c=self.complement(x[...,32:64])
        mf,xf=masked_statistics(f,mask);mc,xc=masked_statistics(c,mask)
        marginal=torch.cat((mf,xf,mc,xc),dim=-1)
        if arm=='BAG':relation=mf*mc
        else:
            if arm=='PERM':
                if permutation is None or permutation.shape!=mask.shape:
                    raise ValueError('PERM requires the frozen token correspondence')
                c=torch.gather(c,1,permutation.unsqueeze(-1).expand(-1,-1,c.shape[-1]))
            relation=masked_statistics(f*c,mask)[0]
        return torch.cat((marginal,relation),dim=-1)

    def forward(self,x,mask,arm,permutation=None):
        result=self.score(self.representation(x,mask,arm,permutation)).squeeze(-1)
        return torch.where(mask.any(1),result,torch.zeros_like(result))

def synthetic_checks():
    """Known three-token pairing: changed correspondence, identical marginals."""
    state=torch.random.get_rng_state();torch.manual_seed(20261117)
    model=FragmentComplementJudge().eval()
    x=torch.zeros(2,4,76);mask=torch.tensor([[True,True,True,False],[False,False,False,False]])
    x[0,0,0]=1.;x[0,1,1]=2.;x[0,2,2]=3.
    x[0,0,32]=4.;x[0,1,33]=1.;x[0,2,34]=2.
    x[0,:3,64]=torch.tensor([.2,.8,.1])
    perm=torch.tensor([[1,2,0,3],[0,1,2,3]])
    with torch.no_grad():
        full=model.representation(x,mask,'FULL')
        bag=model.representation(x,mask,'BAG')
        shuffled=model.representation(x,mask,'PERM',perm)
        assert torch.equal(full[:,:128],bag[:,:128]) and torch.equal(full[:,:128],shuffled[:,:128])
        assert not torch.allclose(full[0,128:],shuffled[0,128:],atol=1e-8,rtol=0)
        assert not torch.allclose(full[0,128:],bag[0,128:],atol=1e-8,rtol=0)
        assert torch.isfinite(model(x,mask,'FULL')).all() and model(x,mask,'FULL')[1]==0
        # Simultaneously reorder every complete token; FULL/BAG must not change.
        order=torch.tensor([2,0,1,3]);xx=x[:,order];mm=mask[:,order]
        for arm in ('FULL','BAG'):
            assert torch.allclose(model(x,mask,arm),model(xx,mm,arm),atol=1e-7,rtol=0)
    for arm in ARMS:
        model.zero_grad(set_to_none=True)
        model(x,mask,arm,perm).square().sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    torch.random.set_rng_state(state)
    return {'same_marginals_all_arms':True,'pairing_changes_relation':True,
            'token_order_invariant_full_bag':True,'empty_tokens_finite_abstention':True,
            'all_arms_finite_gradients':True}
