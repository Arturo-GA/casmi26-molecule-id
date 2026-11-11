"""R7 matched heads and formula-preserving ranking. Frozen R6 is a dependency."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name,'2')
import argparse,copy,hashlib,importlib.util,json,math,multiprocessing,random,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARMS=('global','peaks');SEEDS=(8601,8602,8603);BATCH=32;WIDTH=96
START=time.monotonic();OUT=Path(os.environ.get('CASMI_OUTPUT','/kaggle/working'))

def log(s):print(f'[{time.monotonic()-START:.1f}s] {s}',flush=True)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def save(name,value):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def checkpoint(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');torch.save(value,tmp);tmp.replace(path)
def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def rr(r):return np.where(r<=25,1./r,0.)
def rank(s,t):return 1+int(np.sum(np.delete(s,t)>=s[t]-1e-6)) if t>=0 else 10**9

def protected_scores(base,residual,groups):
    """Keep each formula's score multiset unchanged; rerank only inside it."""
    result=base.copy()
    for group in np.unique(groups):
        ids=np.flatnonzero(groups==group)
        if len(ids)<2:continue
        before=ids[np.argsort(-base[ids],kind='stable')]
        after=ids[np.argsort(-(base[ids]+residual[ids]),kind='stable')]
        result[after]=base[before]
    return result

def load_r6(path):
    spec=importlib.util.spec_from_file_location('r6_dependency',Path(path)/'r6_frozen.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,WIDTH))
        self.query=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,WIDTH))
        self.molecule=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,WIDTH))
        self.bit=nn.Embedding(2049,WIDTH,padding_idx=0)
        self.sign=nn.Embedding(3,WIDTH,padding_idx=0)
        self.magnitude=nn.Linear(1,WIDTH,bias=False)
        self.norm=nn.LayerNorm(WIDTH)
        self.attention=nn.MultiheadAttention(WIDTH,4,dropout=.1,batch_first=True)
        def scorer():return nn.Sequential(nn.Linear(WIDTH*4,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,1))
        self.local_score=scorer();self.global_score=scorer()
    def forward(self,b):
        inverse=b['inverse'];ctx=self.context(b['context'])[inverse]
        padding=~b['context_valid'][inverse]
        tokens=b['tokens'];weight=b['weights'];sign=torch.where(tokens>0,2,torch.where(tokens<0,1,0))
        motif=self.norm(self.bit(tokens.abs())+self.sign(sign)+self.magnitude(weight[:,:,None]))
        matched,_=self.attention(motif,ctx,ctx,key_padding_mask=padding,need_weights=False)
        feature=torch.cat([motif,matched,motif*matched,(motif-matched).abs()],dim=-1)
        local=(self.local_score(feature).squeeze(-1)*weight).sum(1)/weight.sum(1).clamp_min(1.)
        q=self.query(b['query'])[inverse];m=self.molecule(b['molecule'])
        global_feature=torch.cat([q,m,q*m,(q-m).abs()],dim=-1)
        return 3*torch.tanh((local+self.global_score(global_feature).squeeze(-1))/3)

def preflight(device):
    seed_all(8700);model=Head().to(device)
    b=dict(context=torch.randn(2,36,384,device=device),context_valid=torch.ones(2,36,device=device,dtype=torch.bool),
        query=torch.randn(2,384,device=device),molecule=torch.randn(6,384,device=device),
        tokens=torch.randint(-2048,2049,(6,64),device=device),weights=torch.rand(6,64,device=device),
        inverse=torch.tensor([0,0,0,1,1,1],device=device))
    b['context_valid'][:,32:]=False;model.eval()
    with torch.no_grad():
        initial=model(b);assert torch.isfinite(initial).all() and initial.abs().max()<=3
        change=dict(b,context=b['context'].flip(1),context_valid=b['context_valid'].flip(1))
        torch.testing.assert_close(model(change),initial,atol=2e-5,rtol=2e-5)
        change={k:(v.flip(0) if k in ('molecule','tokens','weights','inverse') else v) for k,v in b.items()}
        torch.testing.assert_close(model(change),initial.flip(0),atol=2e-5,rtol=2e-5)
        change=dict(b,tokens=b['tokens'].flip(1),weights=b['weights'].flip(1))
        torch.testing.assert_close(model(change),initial,atol=2e-5,rtol=2e-5)
        change=dict(b,context=torch.cat([b['context'],torch.randn(2,3,384,device=device)],1),
                    context_valid=F.pad(b['context_valid'],(0,3),value=False))
        torch.testing.assert_close(model(change),initial,atol=2e-5,rtol=2e-5)
    opt=torch.optim.AdamW(model.parameters(),lr=.001);model.train()
    def step(net,optimizer):
        optimizer.zero_grad(set_to_none=True);loss=F.cross_entropy(net(b).reshape(2,3),torch.zeros(2,device=device,dtype=torch.long))
        loss.backward();assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);optimizer.step();return float(loss.detach())
    first=step(model,opt)
    path=OUT/'preflight_state.pt'
    checkpoint(path,dict(model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None))
    expected_loss=step(model,opt);expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    other=Head().to(device);other_opt=torch.optim.AdamW(other.parameters(),lr=.001)
    state=torch.load(path,map_location=device,weights_only=True);other.load_state_dict(state['model']);other_opt.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['torch_rng'].cpu())
    if device.type=='cuda':torch.cuda.set_rng_state(state['cuda_rng'].cpu(),device)
    repeated=step(other,other_opt)
    assert abs(repeated-expected_loss)<1e-4
    for k,v in other.state_dict().items():torch.testing.assert_close(v.cpu(),expected[k],atol=1e-4,rtol=1e-4)
    base=np.array([.5,.2,.7,.6,-.1],np.float32);group=np.array([0,1,0,1,2])
    np.testing.assert_array_equal(protected_scores(base,np.zeros(5),group),base)
    changed=protected_scores(base,np.array([1,2,-1,-2,3]),group)
    for g in np.unique(group):np.testing.assert_array_equal(np.sort(base[group==g]),np.sort(changed[group==g]))
    order=np.array([4,2,1,3,0])
    np.testing.assert_array_equal(protected_scores(base[order],np.array([1,2,-1,-2,3])[order],group[order]),changed[order])
    assert changed[4]==base[4]
    path.unlink()
    result=dict(status='PASS',device=str(device),parameters=sum(p.numel() for p in model.parameters()),first_loss=first,
        resume_next_loss_delta=abs(repeated-expected_loss),checks=['pair_order','peak_order','motif_order','masked_padding',
        'finite_gradient','exact_optimizer_rng_resume','zero_residual','formula_score_multiset','singleton_unchanged'])
    save('preflight_'+str(device).replace(':','_')+'.json',result);log('PREFLIGHT '+json.dumps(result))
    del model,other,opt,other_opt,state,expected
    if device.type=='cuda':torch.cuda.empty_cache()

class Cache:
    def __init__(self,config,seed,device):
        self.config=config;self.device=device;self.seed=seed;self.path=Path(config['cache'])/str(seed)
        ready=read(self.path/'READY.json');assert ready['kernel_sha256']==sha(__file__)
        self.panel=read(Path(config['r6'])/'panel.json')
        with np.load(Path(config['r6'])/'arrays.npz') as a:
            self.offsets=a['offsets'];self.cids=a['cand_ids'];self.truth=a['truth'];self.query_mol=a['query_mol'];self.hard=a['hard']
        self.counts=np.diff(self.offsets)
        with np.load(Path(config['r7'])/'motifs.npz') as a:
            self.groups=a['formula_group'];self.tokens=torch.tensor(a['tokens'].astype(np.int64),device=device)
            self.weights=torch.tensor(a['weights'].astype(np.float32),device=device)
        self.context=np.load(self.path/'context.npy',mmap_mode='r');self.context_valid=np.load(self.path/'context_valid.npy',mmap_mode='r')
        self.q=np.load(self.path/'query.npy',mmap_mode='r')
        self.mol=torch.tensor(np.load(self.path/'molecule.npy'),device=device)
        self.base=np.load(self.path/'base.npy',mmap_mode='r')
        self.splits={s:np.array([i for i,r in enumerate(self.panel) if r['split']==s],np.int64) for s in sorted({r['split'] for r in self.panel})}
        self.train_rows=np.full((len(self.panel),17),-1,np.int64)
        for i in self.splits['train']:
            t=int(self.truth[i])
            if t<0:continue
            lo,hi=self.offsets[i:i+2];rows=np.arange(lo,hi);mids=self.cids[rows]
            keep=(self.groups[mids]==self.groups[self.query_mol[i]])&(rows!=lo+t)
            negatives=rows[keep];negatives=negatives[np.argsort(-self.base[negatives],kind='stable')][:16]
            if not len(negatives):continue
            self.train_rows[i,:len(negatives)+1]=np.r_[lo+t,negatives]
        self.train_ids=self.splits['train'][self.train_rows[self.splits['train'],1]>=0]
        assert len(self.train_ids)>=10000
    def batch(self,qids,mids,arm):
        unique,inverse=np.unique(qids,return_inverse=True)
        x=np.array(self.context[unique],dtype=np.float32).reshape(len(unique),4,9,384)
        if arm=='global':x=np.repeat(x[:,:,:1,:],9,axis=2)
        def t(v,dtype=None):return torch.as_tensor(v,device=self.device,dtype=dtype)
        mid=t(mids,torch.long)
        return dict(context=t(x.reshape(len(unique),36,384)),context_valid=t(np.array(self.context_valid[unique]),torch.bool),
            query=t(np.array(self.q[unique])),molecule=self.mol[mid],tokens=self.tokens[mid],weights=self.weights[mid],inverse=t(inverse,torch.long))
    def training_batch(self,ids,arm):
        rows=self.train_rows[ids];valid=rows>=0;safe=np.where(valid,rows,rows[:,:1])
        qids=np.repeat(ids,17);mids=self.cids[safe.ravel()]
        batch=self.batch(qids,mids,arm)
        return batch,torch.tensor(np.array(self.base[safe]),device=self.device),torch.tensor(valid,device=self.device)

def objective(model,batch,base,valid):
    residual=model(batch).reshape(base.shape);target=torch.zeros(len(base),device=base.device,dtype=torch.long)
    combined=(base+residual).masked_fill(~valid,-1e4)
    local=residual.masked_fill(~valid,-1e4)
    return F.cross_entropy(combined,target)+.5*F.cross_entropy(local,target)+.001*residual[valid].square().mean()

def step(model,opt,cache,ids,arm):
    model.train();opt.zero_grad(set_to_none=True);b,base,valid=cache.training_batch(ids,arm)
    loss=objective(model,b,base,valid)
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss; preserve checkpoint and stop')
    loss.backward();norm=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step();return float(loss.detach()),float(norm)

@torch.inference_mode()
def predict(model,cache,ids,arm):
    model.eval();flat=np.concatenate([np.arange(cache.offsets[i],cache.offsets[i+1]) for i in ids])
    qids=np.repeat(ids,cache.counts[ids]);raw=np.empty(len(flat),np.float32)
    for start in range(0,len(flat),256):
        rows=flat[start:start+256];b=cache.batch(qids[start:start+256],cache.cids[rows],arm)
        raw[start:start+256]=model(b).cpu().numpy()
    assert np.isfinite(raw).all() and np.max(np.abs(raw))<=3.00001
    base=np.array(cache.base[flat]);scores=np.empty_like(base);ranks=[];baseline=[];offset=0
    for i in ids:
        end=offset+cache.counts[i];g=cache.groups[cache.cids[flat[offset:end]]]
        scores[offset:end]=protected_scores(base[offset:end],raw[offset:end],g)
        ranks.append(rank(scores[offset:end],cache.truth[i]));baseline.append(rank(base[offset:end],cache.truth[i]));offset=end
    return dict(ids=ids,ranks=np.array(ranks,np.int64),baseline_ranks=np.array(baseline,np.int64),
                scores=scores,base_scores=base,residual=raw)
