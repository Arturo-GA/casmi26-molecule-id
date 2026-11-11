"""Float64 CUDA peak assignment and atom-set relationships; no answer access."""
from common import *
import torch

FEATURES=['coverage','quality','root_loss','nested_loss','cross_view','direct_fraction','water_fraction','ambiguity','assignment_truncation','window_truncation','retained_intensity','comparable_views']

def setup():
    assert torch.cuda.is_available()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(min(1.,6*1024**3/torch.cuda.get_device_properties(0).total_memory))
    torch.use_deterministic_algorithms(True)

def member(sets,values):
    shape=values.shape
    ix=torch.searchsorted(sets,values.reshape(len(values),-1).contiguous())
    found=torch.gather(sets,1,ix.clamp(max=sets.shape[1]-1))==values.reshape(len(values),-1)
    return found.reshape(shape)&(values>0)&(ix.reshape(shape)<sets.shape[1])

class Data:
    def __init__(self):
        with np.load(HERE/'inputs/queries.npz') as z:self.q={k:z[k] for k in z.files}
        with np.load(HERE/'inputs/fragments.npz') as z:self.f={k:z[k] for k in z.files}
        self.m=read(HERE/'inputs/molecules.json');self.queries=read(HERE/'inputs/queries.json')
        self.n=len(self.q['pair_q'])
    def batch(self,indices,device='cuda'):
        indices=np.asarray(indices);qi=self.q['pair_q'][indices];ci=self.q['pair_c'][indices]
        n=max(1,int(max(self.f['offsets'][ci+1]-self.f['offsets'][ci])))
        b={k:self.q[k][qi] for k in ('mz','weights','amplitude','precursor','adduct','energy','valid','comparable')}
        b.update(fmass=np.full((len(ci),n),np.inf),cut=np.zeros((len(ci),n),np.int64),mask=np.zeros((len(ci),n),np.int64),control=np.zeros((len(ci),n),np.int64),whole=np.zeros(len(ci),np.int64),mass=np.zeros(len(ci)),supported=np.zeros(len(ci),bool))
        for j,c in enumerate(ci):
            lo,hi=self.f['offsets'][c:c+2];length=int(hi-lo);m=self.m[c]
            for source,target in [('mass','fmass'),('cuts','cut'),('mask','mask'),('control_mask','control')]:b[target][j,:length]=self.f[source][lo:hi]
            b['whole'][j]=m.get('whole_mask',0);b['mass'][j]=m.get('mass',0);b['supported'][j]=m['supported']
        b['maskset']=np.sort(b['mask'],axis=1)
        b['adduct']=b['adduct'].astype(np.int64)
        return {k:torch.as_tensor(v,device=device) for k,v in b.items()}

@torch.inference_mode()
def assignments(b):
    n=len(b['mz']);dev=b['mz'].device
    carrier_table=torch.tensor([[AD['[M+H]+'],0.],[AD['[M-H]-'],0.],[AD['[M+H]+'],AD['[M+Na]+']],[AD['[M+H]+'],AD['[M+NH4]+']]],device=dev,dtype=torch.float64)
    carriers=carrier_table[b['adduct'].clamp(min=0)]
    carrier_valid=torch.stack((b['valid'],b['valid']&(b['adduct']>=2)),dim=-1)
    hs=torch.arange(-2,4,device=dev,dtype=torch.float64)
    shifts=(carriers[:,:,:,None]+H*hs).reshape(n,V,12)
    cv=carrier_valid[:,:,:,None].expand(n,V,2,6).reshape(n,V,12)
    target=b['mz'][:,:,:,None]-shifts[:,:,None,:]
    tol=torch.maximum(torch.full_like(b['mz'],.005),b['mz']*5e-6)
    lo=torch.searchsorted(b['fmass'],(target-tol[:,:,:,None]).reshape(n,-1).contiguous()).reshape(n,V,P,12)
    hi=torch.searchsorted(b['fmass'],(target+tol[:,:,:,None]).reshape(n,-1).contiguous(),right=True).reshape(n,V,P,12)
    enabled=(b['weights']>0)[:,:,:,None]&cv[:,:,None,:]&b['supported'][:,None,None,None]
    count=(hi-lo)*enabled
    index=lo[:,:,:,:,None]+torch.arange(WINDOW,device=dev)[None,None,None,None,:]
    ok=(index<hi[:,:,:,:,None])&enabled[:,:,:,:,None]
    index=index.clamp(max=b['fmass'].shape[1]-1)
    mass=torch.gather(b['fmass'],1,index.reshape(n,-1)).reshape(index.shape)
    cuts=torch.gather(b['cut'],1,index.reshape(n,-1)).reshape(index.shape)
    err=(mass-target[:,:,:,:,None])/tol[:,:,:,None,None]
    cut_weight=torch.where(cuts<=1,torch.ones_like(mass),torch.full_like(mass,.6))
    dh=hs.repeat(2)
    quality=torch.exp(-.5*err.square())*cut_weight/(1+.25*dh.abs()[None,None,None,:,None])
    quality=torch.where(ok,quality,0.)
    flat=quality.reshape(n,V,P,-1)
    selected=torch.argsort(flat,dim=-1,descending=True,stable=True)[...,:K]
    q=torch.gather(flat,-1,selected)
    ix=torch.gather(index.reshape(n,V,P,-1),-1,selected)
    state=selected//WINDOW
    masks=torch.gather(b['mask'],1,ix.reshape(n,-1)).reshape(ix.shape)
    control=torch.gather(b['control'],1,ix.reshape(n,-1)).reshape(ix.shape)
    return dict(q=q,mask=masks,control=control,dh=dh[state],carrier=state//6,
        coverage=(count.sum(-1)>0).double(),counts=count.sum(-1).double(),assignment_truncation=(count.sum(-1)>K).double(),window_truncation=(count>WINDOW).any(-1).double())

@torch.inference_mode()
def calculate(b,a,control=False):
    q=a['q'];m=a['control'] if control else a['mask'];n=len(q)
    full=b['whole'][:,None,None,None]
    root_valid=member(b['maskset'],full^m)&(m>0)&(m!=full)&(q>0)
    root=(q*root_valid).amax(-1)
    parent=m[:,:,:,:,None,None];child=m[:,:,None,None,:,:]
    loss=parent^child
    possible=((parent&child)==child)&(parent!=child)&(child>0)
    possible&=(a['carrier'][:,:,:,:,None,None]==a['carrier'][:,:,None,None,:,:])
    dh=(a['dh'][:,:,:,:,None,None]-a['dh'][:,:,None,None,:,:]).abs()
    possible&=dh<=2
    possible&=(b['mz'][:,:,:,None,None,None]>b['mz'][:,:,None,None,:,None]+10)
    possible&=member(b['maskset'],loss)
    score=(q[:,:,:,:,None,None]*q[:,:,None,None,:,:]).sqrt()/(1+.25*dh)
    score*=b['amplitude'][:,:,:,None,None,None].sqrt()
    nested=(score*possible).amax(dim=(2,3,5))
    cross=torch.zeros_like(root)
    for vi in range(V):
        for vj in range(V):
            if vi==vj:continue
            ok=(m[:,vi,:,:,None,None]==m[:,vj,None,None,:,:])&(m[:,vi,:,:,None,None]>0)
            ok&=(a['dh'][:,vi,:,:,None,None]==a['dh'][:,vj,None,None,:,:])
            ok&=b['comparable'][:,vi,vj,None,None,None,None]
            sc=(q[:,vi,:,:,None,None]*q[:,vj,None,None,:,:]).sqrt()*b['amplitude'][:,vj,None,None,:,None].sqrt()
            cross[:,vi]=torch.maximum(cross[:,vi],(sc*ok).amax(dim=(2,3,4)))
    valid=b['valid'].double();denom=valid.sum(-1).clamp(min=1)
    def agg(v):return ((v*b['weights']).sum(-1)*valid).sum(-1)/denom
    comparable=b['comparable'].any(-1).double()
    cross_agg=((cross*b['weights']).sum(-1)*comparable).sum(-1)/comparable.sum(-1).clamp(min=1)
    adduct_mass=torch.tensor(list(AD.values()),device=q.device,dtype=torch.float64)[b['adduct'].clamp(min=0)]
    neutral=b['precursor']-adduct_mass
    direct=(b['mass'][:,None]-neutral).abs()/neutral.clamp(min=1)*1e6<=10
    water=(b['mass'][:,None]-neutral-H2O).abs()/(neutral+H2O).clamp(min=1)*1e6<=10
    features=torch.stack([agg(a['coverage']),agg(q.amax(-1)),agg(root),agg(nested),cross_agg,
        (direct*valid).sum(-1)/denom,(water*valid).sum(-1)/denom,agg(a['counts'].log1p()),
        agg(a['assignment_truncation']),agg(a['window_truncation']),b['weights'].sum(dim=(1,2))/denom,comparable.sum(-1)],dim=1)
    features*=b['supported'][:,None]
    assert torch.isfinite(features).all()
    return features

@torch.inference_mode()
def score(data,indices):
    b=data.batch(indices);a=assignments(b)
    return calculate(b,a).cpu().numpy(),calculate(b,a,True).cpu().numpy()
