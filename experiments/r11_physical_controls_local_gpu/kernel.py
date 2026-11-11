"""R11 — What drives the R8 improvement? Matched controls on local GPU.
Preregistered 2026-11-01 before new control training. User explicitly authorized
local GPU experiments in parallel to R10 in Kaggle.

Question: how much evidence for candidate-specific spectral matching remains
after controlling for molecular size/complexity and acquisition metadata?
Do not interpret a ratio of gains as a causal percentage: signals interact.

Data: exactly the frozen R6/R8 inputs, train42998, validation1000,
Enveda evaluation1000 and external741. The held-out panels were already examined;
this is an exploratory mechanism test, not independent confirmation. No access
to the R10 calibration/confirmation queries, labels, results or running notebook.
No new external data, NIST data/weights, identity lookup or submissions.

Two NEW heads x the original three seeds8601/8602/8603:
  descriptors: set all16 physical matching features to zero. Retain exactly
    the six candidate descriptors (heavy atoms, bonds, rings, log counts of
    one/two-cut fragments, support indicator) and11 acquisition metadata values.
  permuted_all: use all16 matching features from a random candidate of the same
    query and candidate-formula group; keep the recipient's descriptors and
    acquisition metadata. Use the ORIGINAL label-free R8 shuffle seed8843.
    This destroys candidate-specific evidence among isomers while retaining
    group-level formula information. Singleton groups remain unchanged.

Architecture and training identical to R8: Head33->128->64->1 with a metadata
gate, residual bounded+/-4. Same R6 frozen score/.07, top16 R6 negatives,
CE(base+residual)+.25CE(residual)+.001mean(residual^2), AdamW.001 wd.01,
batch128, clip1, FP32, max24epochs, patience4 after min5, select only by valMRR.
No new selection/hyperparameter tuning based on evaluation outcomes.

Reference arms: original frozen R8 coverage, differential and scrambled heads,
plus R6. They are re-evaluated without training on the SAME local paired baseline
as the new controls. Report numerical drift against stored T4 outputs separately;
never compare scores/ranks generated with different baselines as a paired effect.

Primary descriptive contrast: differential minus descriptors on external741.
Secondary: coverage-descriptors, differential-permuted_all, permuted_all-descriptors,
and each arm versus frozen. Report Enveda, each external source, multi-view,
known/unknown collision energy, and same-formula ranking diagnostics.
Mean of three seeds (not an ensemble), MRR@25/Top1/Recall25. Paired2000Poisson
bootstrap using connected groups sharing formula OR scaffold, as in R8.
Mechanism supported only if primary lower95%CI>0 and all three deltas>0.
Isomer-specific evidence separately requires differential-permuted_all lowerCI>0
and three positive seeds. Even a positive result does not establish LB benefit.

Integrity: verify pinned inputs and frozen checkpoints, no changes to source
experiments; check control transformations, candidate/view/masked-view invariants,
finite loss/gradients and checkpoint continuation; persist validation selections
before evaluating new controls. Independently recompute all saved ranks.

Resources: local RTX5070Ti16GB, one process, one CPU core/thread, CUDA required.
Allocator cap6GiB, plus limited CUDA context overhead; do not modify clocks/power
or stop other processes. Reuse the installed Torch environment read-only.
Estimate30-60min including preparation; benchmark after first baseline cache.
Maximum2h from run start, check deadlines in all expensive loops, preserve state
on failure or timeout. Save last checkpoint every250steps and each epoch.
No recurring automation, no extra Kaggle notebook and no GitHub push.

"""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
if os.name=='nt':
    import ctypes
    ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
    ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)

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
        if time.time()>deadline:raise RuntimeError('Molecular cache deadline')
        mids=unique[start:start+96]
        if start%9600==0:log(f'CACHE {seed} molecules {start}/{len(unique)}')
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):mol[mids]=model.molecules(data.fp[mids].float(),data.graphs(mids))
    zs=[]
    for start in range(0,len(data.panel),32):
        if time.time()>deadline:raise RuntimeError('Cache deadline')
        if start%2048==0:log(f'CACHE {seed} queries {start}/{len(data.panel)}')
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

def objective(model,batch,base,valid):
    residual=model(batch).reshape(base.shape);target=torch.zeros(len(base),device=base.device,dtype=torch.long)
    combined=(base+residual).masked_fill(~valid,-1e4)
    local=residual.masked_fill(~valid,-1e4)
    return F.cross_entropy(combined,target)+.25*F.cross_entropy(local,target)+.001*residual[valid].square().mean()

def step(model,opt,cache,ids,arm):
    model.train();opt.zero_grad(set_to_none=True);b,base,valid=cache.training_batch(ids,arm)
    loss=objective(model,b,base,valid)
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss; preserve checkpoint and stop')
    loss.backward();norm=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step();return float(loss.detach()),float(norm)

def snapshot(model,opt,rng,state,cache):
    return dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=copy.deepcopy(rng.bit_generator.state),
        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(cache.device),state=copy.deepcopy(state),
        kernel_sha256=sha(__file__),seed=cache.seed)

def fit(cache,arm,epochs,deadline):
    seed=cache.seed;name=f'{arm}_{seed}';seed_all(seed+100);rng=np.random.default_rng(seed+100)
    model=Head().to(cache.device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    state=dict(epoch=1,cursor=0,order=None,steps=0,loss_sum=0.,loss_n=0,history=[],best=-1.,best_epoch=0,bad=0)
    last=OUT/f'last_{name}.pt'
    if last.exists():
        ck=torch.load(last,map_location=cache.device,weights_only=False)
        assert ck['kernel_sha256']==sha(__file__) and ck['seed']==seed
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);rng.bit_generator.state=ck['rng']
        torch.set_rng_state(ck['torch_rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu(),cache.device);state=ck['state'];del ck
    def keep():checkpoint(last,snapshot(model,opt,rng,state,cache))
    while state['epoch']<=epochs:
        ep=state['epoch'];t=time.monotonic()
        if state['order'] is None:
            state['order']=rng.permutation(cache.train_ids);state['cursor']=0;state['loss_sum']=0.;state['loss_n']=0
        while state['cursor']<len(state['order']):
            if time.time()>deadline:keep();raise RuntimeError('Training deadline; incomplete comparison preserved')
            ids=state['order'][state['cursor']:state['cursor']+BATCH]
            # Constant LR makes early stopping/continuation interpretable across caps.
            try:loss,norm=step(model,opt,cache,ids,arm)
            except Exception as exc:
                checkpoint(OUT/f'failure_context_{name}.pt',dict(indices=ids,error=str(exc),checkpoint=snapshot(model,opt,rng,state,cache)))
                raise
            state['cursor']+=len(ids);state['steps']+=1;state['loss_sum']+=loss;state['loss_n']+=1
            if state['steps']%250==0:
                keep();log(f'TRAIN {name} epoch{ep} {state["cursor"]}/{len(state["order"])} loss{state["loss_sum"]/state["loss_n"]:.5f}')
        result=predict(model,cache,cache.splits['validation'],arm);metric=float(rr(result['ranks']).mean())
        if metric>state['best']+1e-12:
            state['best']=metric;state['best_epoch']=ep;state['bad']=0
            checkpoint(OUT/f'model_{name}.pt',dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                arm=arm,seed=seed,epoch=ep,kernel_sha256=sha(__file__)))
        else:state['bad']+=1
        row=dict(epoch=ep,loss=state['loss_sum']/state['loss_n'],validation_mrr25=metric,
            frozen_validation_mrr25=float(rr(result['baseline_ranks']).mean()),seconds=time.monotonic()-t)
        state['history'].append(row);save(f'history_{name}.json',state['history']);log('EPOCH '+name+' '+json.dumps(row))
        state['epoch']+=1;state['order']=None;state['cursor']=0;keep()
        if ep>=5 and state['bad']>=4:break
    selection=dict(arm=arm,seed=seed,best_epoch=state['best_epoch'],validation_mrr25=state['best'],epochs_run=len(state['history']),
        training_queries=len(cache.train_ids),finished_unix=time.time())
    save(f'selection_{name}.json',selection);del model,opt;torch.cuda.empty_cache()
def dependency_groups(rows):
    parent=list(range(len(rows)));seen={}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(rows):
        for field in ('formula','scaffold'):
            k=(field,r[field])
            if k in seen:parent[root(i)]=root(seen[k])
            else:seen[k]=i
    return np.unique([root(i) for i in range(len(rows))],return_inverse=True)[1]

def paired_interval(differences,rows,equal_source=False):
    # Same Poisson weight for every query in a dependent formula/scaffold group,
    # including groups crossing sources. Normalize within each source, then average.
    groups=dependency_groups(rows);ng=int(groups.max())+1
    sources=sorted({r['source'] for r in rows}) if equal_source else ['all'];means=[];sums=[];counts=[]
    for src in sources:
        mask=np.array([r['source']==src or src=='all' for r in rows]);means.append(differences[:,mask].mean(1))
        sums.append(np.bincount(groups[mask],weights=differences[:,mask].mean(0),minlength=ng));counts.append(np.bincount(groups[mask],minlength=ng))
    sums=np.stack(sums);counts=np.stack(counts);rng=np.random.default_rng(20261029);draws=[]
    while sum(map(len,draws))<2000:
        weights=rng.poisson(1.,size=(2200,ng));den=weights@counts.T;ok=(den>0).all(1)
        draws.append(((weights[ok]@sums.T)/den[ok]).mean(1))
    boot=np.concatenate(draws)[:2000];means=np.stack(means)
    return dict(delta_mrr25=float(means.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
        per_seed_delta=means.mean(0).tolist(),per_source_delta={s:float(v.mean()) for s,v in zip(sources,means)},
        n=len(rows),dependency_groups=ng,bootstrap='Poisson grouped, source-normalized' if equal_source else 'Poisson grouped')

"""These are the only changes to the R8 model inputs."""
OriginalCache=Cache
NEW_ARMS=('descriptors','permuted_all')
REFERENCE_ARMS=('coverage','differential','scrambled')
ARMS=NEW_ARMS

class Cache(OriginalCache):
    def batch(self,qids,rows,arm):
        if arm in REFERENCE_ARMS:return super().batch(qids,rows,arm)
        assert arm in NEW_ARMS,arm
        batch=super().batch(qids,rows,'differential')
        if arm=='descriptors':batch['phase']=torch.zeros_like(batch['phase'])
        else:
            ix=torch.tensor(rows,device=self.device,dtype=torch.long)
            batch['phase']=self.phase[self.shuffle[ix]].float()
        return batch

def control_preflight(cache):
    ids=cache.train_ids[:8];rows=cache.train_rows[ids];safe=np.where(rows>=0,rows,rows[:,:1]);qids=np.repeat(ids,17);flat=safe.ravel()
    reference=cache.batch(qids,flat,'differential');desc=cache.batch(qids,flat,'descriptors');permuted=cache.batch(qids,flat,'permuted_all')
    assert torch.count_nonzero(desc['phase'])==0
    for name in ('meta','valid','structure'):
        torch.testing.assert_close(desc[name],reference[name],atol=0,rtol=0)
        torch.testing.assert_close(permuted[name],reference[name],atol=0,rtol=0)
    torch.testing.assert_close(permuted['phase'],cache.phase[cache.shuffle[torch.tensor(flat,device=cache.device)]].float(),atol=0,rtol=0)
    # Verify the full fixed permutation, not only the sampled training batch.
    permutation=cache.shuffle.cpu().numpy();q=np.repeat(np.arange(len(cache.panel)),cache.counts)
    assert np.array_equal(q,q[permutation])
    assert np.array_equal(np.sort(permutation),np.arange(len(permutation)))
    molecules=read(Path(cache.config['r6'])/'molecules.json');_,formula=np.unique([r['formula'] for r in molecules],return_inverse=True)
    assert np.array_equal(formula[cache.cids],formula[cache.cids[permutation]])
    report=dict(status='PASS',rows=len(permutation),rows_assigned_to_different_candidate=int(np.sum(permutation!=np.arange(len(permutation)))),
        descriptor_phase_exactly_zero=True,recipient_structure_and_metadata_preserved=True,permutation_bijective=True,query_and_formula_preserved=True)
    save('control_preflight.json',report);log('CONTROL PREFLIGHT '+json.dumps(report))

def benchmark(cache,deadline,first_cache_seconds):
    measured={}
    for arm in NEW_ARMS:
        seed_all(11000);model=Head().to(cache.device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        ids=cache.train_ids[:BATCH]
        for _ in range(2):step(model,opt,cache,ids,arm)
        torch.cuda.synchronize();t=time.monotonic()
        for _ in range(8):step(model,opt,cache,ids,arm)
        torch.cuda.synchronize();seconds=(time.monotonic()-t)/8
        t=time.monotonic();predict(model,cache,cache.splits['validation'],arm);torch.cuda.synchronize();validation=time.monotonic()-t
        measured[arm]=dict(step_seconds=seconds,validation_seconds=validation,epoch_seconds=1.5*(math.ceil(len(cache.train_ids)/BATCH)*seconds+validation))
        del model,opt;torch.cuda.empty_cache()
    remaining=2*first_cache_seconds+len(SEEDS)*24*sum(v['epoch_seconds'] for v in measured.values())+480
    result=dict(status='PASS',new_models=6,max_epochs=24,measurements=measured,first_cache_seconds=first_cache_seconds,
        estimated_upper_remaining_seconds=remaining,hard_timeout_seconds=7200,deadline_unix=deadline)
    save('resource_plan.json',result);log('RESOURCE PLAN '+json.dumps(result))
    assert remaining<deadline-time.time(),'Not enough budget for the matched24-epoch experiment; do not silently shorten controls'

def aggregate(config):
    panel=read(Path(config['r6'])/'panel.json');arms=REFERENCE_ARMS+NEW_ARMS;loaded={a:[] for a in ('frozen',)+arms};ids=None;rank_checks=0
    with np.load(Path(config['r6'])/'arrays.npz') as a:offsets=a['offsets'];truth=a['truth'];cids=a['cand_ids']
    molecules=read(Path(config['r6'])/'molecules.json');formulas=np.array([r['formula'] for r in molecules]);isomer_rr={a:[] for a in ('frozen',)+arms};isomer_n=None
    drift=[]
    for seed in SEEDS:
        base=None;base_scores=None
        for arm in arms:
            with np.load(OUT/f'evaluation_{arm}_{seed}.npz') as saved:
                if ids is None:ids=saved['ids'].copy()
                else:np.testing.assert_array_equal(ids,saved['ids'])
                scores=saved['scores'].copy();raw=saved['base_scores'].copy();ranks=saved['ranks'].copy();baseline=saved['baseline_ranks'].copy()
                assert np.isfinite(scores).all() and np.isfinite(raw).all()
                assert np.abs(saved['residual']).max()<=4.00001
                if base is None:base=baseline;base_scores=raw
                else:np.testing.assert_array_equal(base,baseline);np.testing.assert_array_equal(base_scores,raw)
            cursor=0;rrs=[];brr=[];eligible=[]
            for j,i in enumerate(ids):
                count=offsets[i+1]-offsets[i];end=cursor+count;t=truth[i];values=scores[cursor:end];frozen=raw[cursor:end]
                expected=10**9 if t<0 else 1+int(sum(values[k]>=values[t]-1e-6 for k in range(count) if k!=t))
                expect_base=10**9 if t<0 else 1+int(sum(frozen[k]>=frozen[t]-1e-6 for k in range(count) if k!=t))
                assert ranks[j]==expected and baseline[j]==expect_base,(arm,seed,int(i));rank_checks+=2
                mids=cids[offsets[i]:offsets[i+1]]
                group=np.flatnonzero(formulas[mids]==formulas[mids[t]]) if t>=0 else np.array([],int)
                has=len(group)>=2;eligible.append(has)
                # True formula is used ONLY for an offline diagnostic, never to rank/select candidates.
                ir=1+int(sum(values[k]>=values[t]-1e-6 for k in group if k!=t)) if has else 10**9
                br=1+int(sum(frozen[k]>=frozen[t]-1e-6 for k in group if k!=t)) if has else 10**9
                rrs.append(ir);brr.append(br);cursor=end
            assert cursor==len(scores);loaded[arm].append(ranks);isomer_rr[arm].append(rr(np.array(rrs)))
            if arm==arms[0]:isomer_rr['frozen'].append(rr(np.array(brr)))
            if isomer_n is None:isomer_n=np.array(eligible,bool)
            else:np.testing.assert_array_equal(isomer_n,np.array(eligible,bool))
            if arm in REFERENCE_ARMS:
                with np.load(Path(config['r8_output'])/f'evaluation_{arm}_{seed}.npz') as old:
                    np.testing.assert_array_equal(ids,old['ids'])
                    drift.append(dict(arm=arm,seed=seed,max_base_score_difference=float(np.abs(raw-old['base_scores']).max()),
                        changed_baseline_ranks=int(np.sum(baseline!=old['baseline_ranks'])),max_residual_difference=float(np.abs((scores-raw)-old['residual']).max()),changed_combined_ranks=int(np.sum(ranks!=old['ranks']))))
        loaded['frozen'].append(base)
    loaded={a:np.stack(v) for a,v in loaded.items()};values={a:rr(v) for a,v in loaded.items()};isomer_rr={a:np.stack(v) for a,v in isomer_rr.items()}
    rows=[panel[i] for i in ids];source=np.array([r['source'] for r in rows]);enveda=source=='enveda-180'
    masks=dict(enveda=enveda,ood=~enveda,multiview=np.array([r['n_views']>=2 for r in rows]))
    for src in sorted(set(source)):masks['source_'+src]=source==src
    with np.load(Path(config['r6'])/'arrays.npz') as a:known=(a['metadata'][ids,:,3]*a['view_valid'][ids]).sum(1)>0
    masks['known_energy']=known;masks['unknown_energy']=~known
    contrasts=[('differential','descriptors'),('coverage','descriptors'),('differential','permuted_all'),('permuted_all','descriptors')]+[(a,'frozen') for a in arms]
    panels={}
    for name,mask in masks.items():
        if not mask.any():continue
        selected=[r for r,k in zip(rows,mask) if k]
        comparison={a+'_minus_'+b:paired_interval(values[a][:,mask]-values[b][:,mask],selected) for a,b in contrasts}
        iso=mask&isomer_n;iso_rows=[r for r,k in zip(rows,iso) if k]
        panels[name]=dict(n=int(mask.sum()),arms={a:dict(mrr25=float(v[:,mask].mean()),per_seed=v[:,mask].mean(1).tolist(),top1=float((loaded[a][:,mask]==1).mean()),recall25=float((loaded[a][:,mask]<=25).mean())) for a,v in values.items()},comparisons=comparison,
            within_true_formula_diagnostic=dict(n=int(iso.sum()),not_a_retrieval_metric=True,mrr={a:float(v[:,iso].mean()) for a,v in isomer_rr.items()} if iso.any() else {},
                differential_minus_permuted=paired_interval(isomer_rr['differential'][:,iso]-isomer_rr['permuted_all'][:,iso],iso_rows) if iso.any() else None))
    primary=panels['ood']['comparisons']['differential_minus_descriptors'];specific=panels['ood']['comparisons']['differential_minus_permuted_all']
    report=dict(status='COMPLETE_AUDITED',experiment='R11-PHYSICAL-CONTROLS',primary=primary,
        evidence_beyond_descriptors=primary['ci95'][0]>0 and min(primary['per_seed_delta'])>0,
        evidence_beyond_within_formula_permutation=specific['ci95'][0]>0 and min(specific['per_seed_delta'])>0,
        panels=panels,audit=dict(status='PASS',independently_recomputed_ranks=rank_checks,paired_baseline_identical=True),numerical_drift_vs_t4=drift,
        selection=[read(OUT/f'selection_{a}_{s}.json') for a in NEW_ARMS for s in SEEDS],
        exploratory_reused_panels=True,independent_confirmation=False,competition_submission=False,kernel_sha256=sha(__file__),elapsed_seconds=time.monotonic()-START)
    save('metrics.json',report);save('evaluation_ids.json',rows)
    log('R11 COMPLETE '+json.dumps(dict(primary=primary,evidence_beyond_descriptors=report['evidence_beyond_descriptors'],evidence_beyond_within_formula_permutation=report['evidence_beyond_within_formula_permutation'],seconds=report['elapsed_seconds'])))

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/'results'

def progress(stage,**extra):
    save('run_state.json',dict(stage=stage,pid=os.getpid(),updated_unix=time.time(),elapsed_seconds=time.monotonic()-START,**extra))
    log('STAGE '+stage+' '+json.dumps(extra))

def verified_config():
    manifest=read(HERE/'build_manifest.json')
    assert sha(__file__)==manifest['kernel_sha256'],'Kernel changed after build'
    config=dict(r6=str(ROOT/'r6_multiview_transfer_gpu/upload'),r8=str(ROOT/'r8_physical_evidence_gpu/upload'),
        weights=str(ROOT/'r6_multiview_transfer_gpu/remote_output'),r8_output=str(ROOT/'r8_physical_evidence_gpu/remote_output'),cache=str(HERE/'cache'))
    assert sha(Path(config['r6'])/'input_manifest.json')==manifest['r6_manifest_sha256']
    assert sha(Path(config['r8'])/'r8_manifest.json')==manifest['r8_manifest_sha256']
    for folder,name in [('r6','input_manifest.json'),('r8','r8_manifest.json')]:
        for filename,expected in read(Path(config[folder])/name)['files'].items():
            assert sha(Path(config[folder])/filename)==expected,(folder,filename)
    for filename,expected in manifest['weights'].items():
        folder='weights' if filename.startswith('model_late_') else 'r8_output'
        assert sha(Path(config[folder])/filename)==expected,filename
    for filename,expected in manifest['source_files'].items():
        assert sha(ROOT.parent/filename)==expected,filename
    return config,manifest

def main():
    import platform,sys
    p=argparse.ArgumentParser();p.add_argument('--preflight-only',action='store_true');args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    # An OS lock is released even on a crash. A second process cannot launch this experiment.
    import msvcrt
    lock=(HERE/'run.lock').open('a+b');lock.seek(0)
    if lock.read(1)==b'':lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    assert not (OUT/'metrics.json').exists(),'R11 already completed; refuse duplicate run'
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert torch.cuda.is_available(),'CUDA required'
    torch.cuda.set_device(0);device=torch.device('cuda',0)
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.,6*1024**3/total),0)
    config,manifest=verified_config()
    preflight(device)
    identity=dict(kernel_sha256=sha(__file__),config=config,gpu=torch.cuda.get_device_name(0),torch=torch.__version__,numpy=np.__version__,
        python=sys.executable,platform=platform.platform(),cpu_threads=1,cpu_affinity_mask=1,gpu_allocator_cap_gib=6.,
        inputs_verified=True,frozen_checkpoints_verified=len(manifest['weights']),pid=os.getpid(),started_unix=time.time())
    if args.preflight_only:
        save('local_preflight.json',dict(status='PASS',**identity));log('LOCAL PREFLIGHT PASS');return
    deadline=time.time()+7200;identity['deadline_unix']=deadline;save('run_identity.json',identity)
    for seed in SEEDS:
        progress('BUILDING_CACHE',seed=seed,deadline_unix=deadline)
        build_cache(config,seed,device,deadline);cache=Cache(config,seed,device)
        if seed==SEEDS[0]:
            control_preflight(cache)
            benchmark(cache,deadline,read(OUT/f'cache_audit_{seed}.json')['elapsed_seconds'])
        for arm in NEW_ARMS:
            progress('TRAINING',seed=seed,arm=arm,deadline_unix=deadline)
            fit(cache,arm,24,deadline)
        del cache;torch.cuda.empty_cache()
    models={f'model_{a}_{s}.pt':sha(OUT/f'model_{a}_{s}.pt') for a in NEW_ARMS for s in SEEDS}
    assert all((OUT/f'selection_{a}_{s}.json').exists() for a in NEW_ARMS for s in SEEDS)
    save('training_complete.json',dict(new_models=6,hashes=models,test_evaluation_starts_now=True,updated_unix=time.time()))
    for seed in SEEDS:
        assert time.time()<deadline,'Evaluation deadline exceeded'
        cache=Cache(config,seed,device)
        ids=np.array([i for i,r in enumerate(cache.panel) if r['split'] not in ('train','validation')],np.int64)
        for arm in REFERENCE_ARMS+NEW_ARMS:
            assert time.time()<deadline,'Evaluation deadline exceeded'
            progress('EVALUATING',seed=seed,arm=arm)
            path=(OUT if arm in NEW_ARMS else Path(config['r8_output']))/f'model_{arm}_{seed}.pt'
            expected=models[path.name] if arm in NEW_ARMS else manifest['weights'][path.name]
            assert sha(path)==expected
            ck=torch.load(path,map_location=device,weights_only=True);assert ck['arm']==arm and ck['seed']==seed
            if arm in NEW_ARMS:assert ck['kernel_sha256']==sha(__file__)
            model=Head().to(device);model.load_state_dict(ck['state_dict'])
            result=predict(model,cache,ids,arm);np.savez_compressed(OUT/f'evaluation_{arm}_{seed}.npz',**result)
            del model,ck,result
        del cache;torch.cuda.empty_cache()
    progress('AUDITING_AND_AGGREGATING');aggregate(config)
    save('completion.json',dict(status='COMPLETE_AUDITED',elapsed_seconds=time.monotonic()-START,
        peak_cuda_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,peak_cuda_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
        output_sha256={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.npz','.pt')},competition_submission=False))
    progress('COMPLETE_AUDITED')

if __name__=='__main__':
    try:main()
    except Exception as exc:
        OUT.mkdir(parents=True,exist_ok=True)
        save('failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-START,updated_unix=time.time()))
        progress('FAILED',error=repr(exc));raise
