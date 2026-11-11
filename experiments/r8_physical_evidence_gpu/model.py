"""R8 learns how to weight explicit physical evidence; R6 remains frozen."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ.setdefault(name,'2')
import argparse,copy,hashlib,importlib.util,json,math,multiprocessing,random,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ARMS=('coverage','differential','scrambled');SEEDS=(8601,8602,8603);BATCH=128
START=time.monotonic();OUT=Path(os.environ.get('CASMI_OUTPUT','/kaggle/working'))
def log(s):print(f'[{time.monotonic()-START:.1f}s] {s}',flush=True)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def save(name,v):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def checkpoint(path,value):
    tmp=path.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(path)
def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def rr(r):return np.where(r<=25,1./r,0.)
def rank(s,t):return 1+int(np.sum(np.delete(s,t)>=s[t]-1e-6)) if t>=0 else 10**9
def dependency(path):
    spec=importlib.util.spec_from_file_location('r6_frozen',Path(path)/'r6_frozen.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.evidence=nn.Sequential(nn.Linear(33,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
        self.quality=nn.Sequential(nn.Linear(11,32),nn.GELU(),nn.Linear(32,1))
    def forward(self,b):
        x=torch.cat([b['phase'],b['meta'],b['structure'][:,None,:].expand(-1,4,-1)],-1)
        score=self.evidence(x).squeeze(-1);gate=self.quality(b['meta']).squeeze(-1).masked_fill(~b['valid'],-1e4)
        weights=gate.softmax(-1);raw=(score*weights).sum(-1)
        return 4*torch.tanh(raw/4)*b['structure'][:,-1]

def preflight(device):
    seed_all(8800);model=Head().to(device)
    b=dict(phase=torch.rand(6,4,16,device=device),meta=torch.rand(6,4,11,device=device),
        structure=torch.rand(6,6,device=device),valid=torch.ones(6,4,device=device,dtype=torch.bool))
    b['structure'][:,-1]=1;b['valid'][:,-1]=False;model.eval()
    with torch.no_grad():
        score=model(b);assert torch.isfinite(score).all() and score.abs().max()<=4
        torch.testing.assert_close(model({k:v.flip(0) for k,v in b.items()}),score.flip(0),atol=1e-6,rtol=1e-6)
        changed={k:(v.flip(1) if k!='structure' else v) for k,v in b.items()}
        torch.testing.assert_close(model(changed),score,atol=1e-6,rtol=1e-6)
        changed={k:v.clone() for k,v in b.items()};changed['phase'][:,-1]=100;changed['meta'][:,-1]=100
        torch.testing.assert_close(model(changed),score,atol=1e-6,rtol=1e-6)
        changed={k:v.clone() for k,v in b.items()};changed['structure'][:,-1]=0
        assert (model(changed)==0).all()
    opt=torch.optim.AdamW(model.parameters(),lr=.001);model.train()
    def run(m,o):
        o.zero_grad(set_to_none=True);loss=F.cross_entropy(m(b).reshape(2,3),torch.zeros(2,device=device,dtype=torch.long))
        loss.backward();assert torch.isfinite(loss)
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step();return float(loss.detach())
    first=run(model,opt);path=OUT/'preflight.pt'
    checkpoint(path,dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None))
    loss=run(model,opt);expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    other=Head().to(device);oo=torch.optim.AdamW(other.parameters(),lr=.001);ck=torch.load(path,map_location=device,weights_only=True)
    other.load_state_dict(ck['model']);oo.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['rng'].cpu())
    if device.type=='cuda':torch.cuda.set_rng_state(ck['cuda'].cpu(),device)
    repeated=run(other,oo);assert abs(loss-repeated)<1e-5
    for k,v in other.state_dict().items():torch.testing.assert_close(v.cpu(),expected[k],atol=1e-5,rtol=1e-5)
    path.unlink();result=dict(status='PASS',device=str(device),parameters=sum(p.numel() for p in model.parameters()),
        first_loss=first,resume_next_loss_delta=abs(loss-repeated),invariants=['candidate','view','masked_view','unsupported_zero'])
    save('preflight_'+str(device).replace(':','_')+'.json',result);log('PREFLIGHT '+json.dumps(result))

@torch.inference_mode()
def build_cache(config,seed,device,deadline):
    path=Path(config['cache'])/str(seed);path.mkdir(parents=True,exist_ok=True)
    if (path/'READY.json').exists():assert read(path/'READY.json')['kernel_sha256']==sha(__file__);return
    t=time.monotonic();r6=dependency(config['r8']);data=r6.Data(config['r6'],device)
    manifest=read(Path(config['r8'])/'r8_manifest.json');wp=Path(config['weights'])/f'model_late_{seed}.pt'
    assert sha(wp)==manifest['weights'][wp.name]
    ck=torch.load(wp,map_location=device,weights_only=True);model=r6.Model('late').to(device);model.load_state_dict(ck['state_dict']);model.eval();del ck
    mol=torch.zeros(data.n_mol,384,device=device);unique=np.unique(data.a['cand_ids'])
    for start in range(0,len(unique),96):
        mids=unique[start:start+96]
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):mol[mids]=model.molecules(data.fp[mids].float(),data.graphs(mids))
    zs=[]
    for start in range(0,len(data.panel),32):
        if time.time()>deadline:raise RuntimeError('Cache deadline')
        ids=np.arange(start,min(start+32,len(data.panel)));p,m,v=data.views(ids)
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):q,_=model.spectrum(p,m,v)
        zs.append(F.normalize(q.float(),dim=-1))
    zs=torch.cat(zs);qid=np.repeat(np.arange(len(data.panel)),data.counts);base=np.empty(len(qid),np.float32)
    for start in range(0,len(qid),4096):
        q=torch.tensor(qid[start:start+4096],device=device);mid=torch.tensor(data.a['cand_ids'][start:start+4096],device=device,dtype=torch.long)
        base[start:start+4096]=((zs[q]*mol[mid]).sum(-1)/.07).cpu().numpy()
    assert np.isfinite(base).all();np.save(path/'base.npy',base)
    audit=dict(status='COMPLETE',seed=seed,elapsed_seconds=time.monotonic()-t,kernel_sha256=sha(__file__),frozen_checkpoint_sha256=sha(wp))
    (path/'READY.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');save(f'cache_audit_{seed}.json',audit);log('CACHE COMPLETE '+json.dumps(audit))
    del data,model,mol,zs;torch.cuda.empty_cache() if device.type=='cuda' else None

class Cache:
    def __init__(self,config,seed,device):
        self.config=config;self.seed=seed;self.device=device;self.path=Path(config['cache'])/str(seed)
        assert read(self.path/'READY.json')['kernel_sha256']==sha(__file__)
        self.base=np.load(self.path/'base.npy',mmap_mode='r');self.panel=read(Path(config['r6'])/'panel.json')
        with np.load(Path(config['r6'])/'arrays.npz') as a:
            self.offsets=a['offsets'];self.cids=a['cand_ids'];self.truth=a['truth'];self.hard=a['hard']
            self.meta=torch.tensor(a['metadata'],device=device);self.valid=torch.tensor(a['view_valid'],device=device)
        with np.load(Path(config['r8'])/'physical.npz') as a:
            self.phase=torch.tensor(a['phase'],device=device);self.structure=torch.tensor(a['structure'],device=device)
            self.shuffle=torch.tensor(a['shuffle'].astype(np.int64),device=device)
        self.counts=np.diff(self.offsets);self.splits={s:np.array([i for i,r in enumerate(self.panel) if r['split']==s],np.int64) for s in sorted({r['split'] for r in self.panel})}
        self.train_rows=np.full((len(self.panel),17),-1,np.int64)
        for i in self.splits['train']:
            lo,hi=self.offsets[i:i+2];t=self.truth[i]
            if t<0:continue
            rows=np.arange(lo,hi);neg=rows[rows!=lo+t];neg=neg[np.argsort(-self.base[neg],kind='stable')][:16]
            if len(neg):self.train_rows[i,:len(neg)+1]=np.r_[lo+t,neg]
        self.train_ids=self.splits['train'][self.train_rows[self.splits['train'],1]>=0]
    def batch(self,qids,rows,arm):
        q=torch.tensor(qids,device=self.device,dtype=torch.long);ix=torch.tensor(rows,device=self.device,dtype=torch.long)
        phase=self.phase[ix].float()
        if arm=='coverage':phase[:,:,8:]=0
        if arm=='scrambled':phase[:,:,8:]=self.phase[self.shuffle[ix],:,8:].float()
        mid=torch.tensor(self.cids[rows],device=self.device,dtype=torch.long)
        return dict(phase=phase,meta=self.meta[q],valid=self.valid[q],structure=self.structure[mid])
    def training_batch(self,ids,arm):
        rows=self.train_rows[ids];valid=rows>=0;safe=np.where(valid,rows,rows[:,:1])
        return self.batch(np.repeat(ids,17),safe.ravel(),arm),torch.tensor(np.array(self.base[safe]),device=self.device),torch.tensor(valid,device=self.device)

@torch.inference_mode()
def predict(model,cache,ids,arm):
    model.eval();flat=np.concatenate([np.arange(cache.offsets[i],cache.offsets[i+1]) for i in ids]);qids=np.repeat(ids,cache.counts[ids])
    residual=np.empty(len(flat),np.float32)
    for start in range(0,len(flat),2048):residual[start:start+2048]=model(cache.batch(qids[start:start+2048],flat[start:start+2048],arm)).cpu().numpy()
    assert np.isfinite(residual).all() and np.abs(residual).max()<=4.00001
    base=np.array(cache.base[flat]);scores=base+residual;ranks=[];baseline=[];offset=0
    for i in ids:
        end=offset+cache.counts[i];ranks.append(rank(scores[offset:end],cache.truth[i]));baseline.append(rank(base[offset:end],cache.truth[i]));offset=end
    return dict(ids=ids,ranks=np.array(ranks,np.int64),baseline_ranks=np.array(baseline,np.int64),scores=scores,base_scores=base,residual=residual)
