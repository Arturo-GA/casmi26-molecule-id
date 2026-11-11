import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r51_common import *
sys.path.insert(0,str(R46))
from selector_model import settings,torch
from panel import metric,summary,contrast
from torch import nn
from torch.nn import functional as F
ARMS=('public_context','own_context','metadata_public','shuffled_public');SEEDS=(510,511,512)

class Gate(nn.Module):
    def __init__(self,arm):
        super().__init__();assert arm in ARMS;self.arm=arm
        self.project=nn.Sequential(nn.Linear(346,128),nn.LayerNorm(128),nn.GELU())
        self.context=nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,64),nn.GELU())
        self.output=nn.Linear(64,1);nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
    def forward(self,x,valid):
        if self.arm=='metadata_public':x=torch.cat((torch.zeros_like(x[...,:320]),x[...,320:342],torch.zeros_like(x[...,342:])),dim=-1)
        local=self.project(x);average=(local*valid[...,None]).sum(1)/valid.sum(1,keepdim=True);context=average[:,None,:].expand_as(local)
        logits=self.output(self.context(torch.cat((local,context),-1))).squeeze(-1).masked_fill(~valid,-torch.inf)
        return logits.softmax(-1)

class Fit:
    def __init__(self):
        self.x=loadz(HERE/'cache/fit_features.npz');self.y=loadz(HERE/'cache/fit_targets.npz');self.n=len(self.x['valid'])
    def batch(self,indices,seed,drop=True):
        rng=np.random.default_rng(seed);valid=self.x['valid'][indices].copy();public=self.y['public'][indices].copy();shuffled=public.copy()
        for q,mask in enumerate(valid):
            n=int(mask.sum());shuffled[q,:n]=public[q,rng.permutation(n)]
        if drop:
            valid&=rng.random(valid.shape)>=.20
            for q in np.flatnonzero(~valid.any(1)):valid[q,int(rng.choice(np.flatnonzero(self.x['valid'][indices[q]])))]=True
        arrays=dict(features=self.x['features'][indices],valid=valid,public=public,shuffled=shuffled,own=self.y['own'][indices],candidates=self.y['valid_candidates'][indices])
        return {k:torch.tensor(v,device='cuda') for k,v in arrays.items()}
    def loss(self,w,b,arm):
        source=b['own'] if arm=='own_context' else b['shuffled'] if arm=='shuffled_public' else b['public']
        scores=(w[...,None]*source).sum(1).masked_fill(~b['candidates'],-1e9)
        rank=F.cross_entropy(scores,torch.zeros(len(w),device=w.device,dtype=torch.long))
        kl=(w*(w.clamp_min(1e-9).log()+b['valid'].sum(1,keepdim=True).float().log())).sum(1).mean()
        return rank+.01*kl

class Panel:
    def __init__(self,name):
        self.name=name;self.x=loadz(HERE/f'cache/{name}_features.npz');self.c=loadz(HERE/f'cache/{name}_evaluation.npz');self.raw=np.load(HERE/f'cache/{name}_public_scores.npy');self.uniform=self.x['valid']/self.x['valid'].sum(1,keepdims=True);self.baseline=self.metrics(self.uniform)
    def metrics(self,weights):
        assert weights.shape==self.uniform.shape and np.isfinite(weights).all();assert np.max(abs(weights[~self.x['valid']]),initial=0)<1e-9;np.testing.assert_allclose(weights.sum(1),1,rtol=0,atol=2e-6)
        out=[]
        for q,w in enumerate(weights):
            lo,hi=self.c['offsets'][q:q+2];score=self.raw[lo:hi]@(w.astype(float)/w.sum(dtype=float));grouped=np.full(int(self.c['group_count'][q]),-np.inf);np.maximum.at(grouped,self.c['group_index'][lo:hi],score);out.append(metric(grouped,int(self.c['truth'][q])))
        return np.stack(out)
    @torch.inference_mode()
    def weights(self,model):
        model.eval();out=[]
        for lo in range(0,len(self.uniform),128):out.append(model(torch.tensor(self.x['features'][lo:lo+128],device='cuda'),torch.tensor(self.x['valid'][lo:lo+128],device='cuda')).cpu().numpy())
        return np.concatenate(out)

def checkpoint(path,data):
    path=Path(path);tmp=path.with_suffix('.tmp');torch.save(data,tmp);os.replace(tmp,path)
