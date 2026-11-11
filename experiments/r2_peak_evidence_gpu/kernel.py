"""R2: bounded Kaggle GPU comparison of candidate-conditioned peak evidence."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,copy,hashlib,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARMS=('unordered','ordered','proxy','random')
SEEDS=(7301,7302,7303)
START=time.monotonic()
OUT=Path(os.environ.get('CASMI_OUTPUT','/kaggle/working'))

def log(s): print(f'[{time.monotonic()-START:.1f}s] {s}',flush=True)
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(name,value): (OUT/name).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
def seed_all(seed): random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def direction(key,seed): return 1. if hashlib.sha256(f'r2direction:{seed}:{key}'.encode()).digest()[0]%2 else -1.

class Data:
    def __init__(self,path,device):
        self.path=Path(path);self.device=device
        self.manifest=json.loads((self.path/'input_manifest.json').read_text())
        assert self.manifest['experiment']=='R2-PEAK-GPU'
        for name,value in self.manifest['files'].items():assert sha(self.path/name)==value,(name,'hash mismatch')
        self.panel=json.loads((self.path/'panel.json').read_text())
        with np.load(self.path/'r2_inputs.npz') as a: self.arr={k:a[k] for k in a.files}
        self.offsets=self.arr['offsets'];self.truth=self.arr['truth']
        self.counts=np.diff(self.offsets);self.n=len(self.truth)
        assert self.n==len(self.panel) and self.offsets[0]==0
        assert self.counts.min()>=8 and self.counts.max()<=128
        assert self.truth.dtype==np.int64 and self.offsets.dtype==np.int64
        assert (self.truth>=0).all() and (self.truth<self.counts).all()
        assert self.arr['peaks'].dtype==np.float32 and self.arr['evidence'].dtype==np.float16
        for name in ('peaks','evidence','phase','structure'):assert np.isfinite(self.arr[name]).all(),name
        self.splits={s:np.array([i for i,r in enumerate(self.panel) if r['split']==s],np.int64)
                     for s in ('train','validation','evaluation','riken_transfer')}
        assert len(self.splits['train'])>=400 and len(self.splits['validation'])>=50 and len(self.splits['evaluation'])>=100
        for a,b in [('train','validation'),('train','evaluation'),('validation','evaluation'),
                    ('train','riken_transfer'),('validation','riken_transfer')]:
            for field in ('key','formula','scaffold'):
                assert not {self.panel[i][field] for i in self.splits[a]} & {self.panel[i][field] for i in self.splits[b]},(a,b,field)
        self.peaks=torch.tensor(self.arr['peaks'],device=device)
        self.evidence=torch.tensor(self.arr['evidence'],device=device)
        self.phase=torch.tensor(self.arr['phase'],device=device)
        self.structure=torch.tensor(self.arr['structure'],device=device)
        self.qids=torch.tensor(np.repeat(np.arange(self.n),self.counts),device=device,dtype=torch.long)
        self.proxy=torch.tensor(self.arr['proxy_sign'],device=device)
        self.random=torch.ones(self.n,device=device)
    def set_seed(self,seed):
        self.random=torch.tensor([direction(r['key'],seed) for r in self.panel],device=self.device)
    def batch(self,indices):
        counts=self.counts[indices]; width=int(counts.max())
        local=np.arange(width)[None,:];valid=local<counts[:,None]
        ids=self.offsets[indices,None]+np.minimum(local,counts[:,None]-1)
        ids=torch.tensor(ids.reshape(-1),device=self.device,dtype=torch.long)
        q=self.qids[ids]
        peaks=self.peaks[q];x=torch.cat([peaks,self.evidence[ids].float()],dim=-1)
        return dict(x=x,phase=self.phase[ids],structure=self.structure[ids],
                    proxy=self.proxy[q],random=self.random[q],
                    valid=torch.tensor(valid,device=self.device),
                    target=torch.tensor(self.truth[indices],device=self.device),shape=(len(indices),width))

class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.peak=nn.Sequential(nn.Linear(8,24),nn.SiLU(),nn.Linear(24,24),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(3*(48+15)+5,96),nn.SiLU(),nn.Linear(96,24),nn.SiLU(),nn.Linear(24,1))
    def forward(self,b,arm):
        x=b['x'];w=x[...,3:4];mask=w>0
        v=self.peak(x)
        avg=(v*w).sum(dim=2)
        maximum=v.masked_fill(~mask,-10000.).max(dim=2).values
        e=torch.cat([avg,maximum,b['phase']],dim=-1)
        delta=e[:,1]-e[:,0]
        if arm=='unordered':delta=delta*0
        elif arm in ('proxy','random'):delta=delta*b[arm][:,None]
        elif arm!='ordered':raise ValueError(arm)
        features=torch.cat([e.mean(dim=1),(e[:,1]-e[:,0]).abs(),delta,b['structure']],dim=-1)
        scores=self.head(features).squeeze(-1).float().reshape(b['shape'])
        return scores.masked_fill(~b['valid'],-10000.)

def rr(r): return np.where(r<=25,1./r,0.)

@torch.inference_mode()
def predict(model,data,indices,arm):
    model.eval();ranks=[];flat=[]
    for start in range(0,len(indices),8):
        ids=indices[start:start+8];b=data.batch(ids);s=model(b,arm).cpu().numpy()
        assert np.isfinite(s).all()
        for j,i in enumerate(ids):
            row=s[j,:data.counts[i]];target=data.truth[i]
            ranks.append(1+int(np.sum(np.delete(row,target)>=row[target]-1e-7)))
            flat.append(row)
    return np.array(ranks),flat

def preflight(data):
    seed_all(20261029);model=Ranker().to(data.device);data.set_seed(7301)
    ids=data.splits['train'][:2];b=data.batch(ids)
    model.eval()
    with torch.no_grad():
        original=model(b,'unordered')
        swapped=dict(b,x=b['x'].flip(1),phase=b['phase'].flip(1),proxy=-b['proxy'])
        torch.testing.assert_close(original,model(swapped,'unordered'))
        torch.testing.assert_close(model(b,'proxy'),model(swapped,'proxy'))
        assert not torch.allclose(model(b,'ordered'),model(swapped,'ordered'))
        # Network does not see candidate position and must be permutation equivariant.
        perm=torch.arange(b['x'].shape[0]-1,-1,-1,device=data.device)
        permuted={k:(v[perm] if k in ('x','phase','structure','proxy','random') else v) for k,v in b.items()}
        permuted['valid']=b['valid'].reshape(-1)[perm].reshape(b['shape'])
        torch.testing.assert_close(model(b,'ordered').reshape(-1)[perm],model(permuted,'ordered').reshape(-1))
    model.train();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    for arm in ARMS:
        opt.zero_grad(set_to_none=True);loss=F.cross_entropy(model(b,arm),b['target'])
        assert torch.isfinite(loss);loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    model.eval();ref=model(b,'ordered').detach().cpu()
    torch.save(model.state_dict(),OUT/'preflight_weights.pt')
    check=Ranker().to(data.device);check.load_state_dict(torch.load(OUT/'preflight_weights.pt',map_location=data.device,weights_only=True))
    check.eval();torch.testing.assert_close(ref,check(b,'ordered').detach().cpu())
    result=dict(status='PASS',device=str(data.device),dtype=str(b['x'].dtype),
        checks=['hashes','split_exclusions','complete_input_load','candidate_bounds','int64_labels',
                'swap_invariance_unordered','proxy_swap_invariance','ordered_sensitivity',
                'candidate_permutation','finite_forward_backward','state_roundtrip'],
        n_queries=data.n,candidate_rows=int(data.offsets[-1]),parameters=sum(p.numel() for p in model.parameters()))
    write('preflight.json',result);log('PREFLIGHT '+json.dumps(result))
    del model,opt,check

def step(model,opt,scaler,b,arm,amp):
    model.train();opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=amp):
        scores=model(b,arm);loss=F.cross_entropy(scores,b['target'])
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
    scaler.scale(loss).backward();scaler.unscale_(opt)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient')
    scaler.step(opt);scaler.update()
    return float(loss.detach())

def benchmark(data):
    seed_all(7310);model=Ranker().to(data.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024.)
    # Largest pools conservatively estimate memory/time; this does not use model accuracy.
    ids=sorted(data.splits['train'],key=lambda i:-data.counts[i])[:8];b=data.batch(np.array(ids))
    for _ in range(3):step(model,opt,scaler,b,'ordered',True)
    torch.cuda.synchronize();t=time.monotonic()
    for _ in range(10):step(model,opt,scaler,b,'ordered',True)
    torch.cuda.synchronize();per_step=(time.monotonic()-t)/10
    t=time.monotonic();predict(model,data,data.splits['validation'],'ordered');torch.cuda.synchronize()
    val_seconds=time.monotonic()-t
    epoch_est=math.ceil(len(data.splits['train'])/8)*(per_step+.003)+val_seconds
    epochs=min(12,int((1500-(time.monotonic()-START)-120)/(len(ARMS)*len(SEEDS)*epoch_est)))
    assert epochs>=3,f'Budget too small for fair comparison: {epochs} epochs'
    result=dict(step_seconds=per_step,validation_seconds=val_seconds,estimated_epoch_seconds=epoch_est,
                fixed_epochs=epochs,batch_queries=8,total_models=len(ARMS)*len(SEEDS),
                expected_training_seconds=epochs*epoch_est*len(ARMS)*len(SEEDS))
    write('resource_plan.json',result);log('RESOURCE PLAN '+json.dumps(result))
    del model,opt,scaler,b;torch.cuda.empty_cache()
    return epochs

def train_one(data,arm,seed,epochs):
    seed_all(seed);data.set_seed(seed);rng=np.random.default_rng(seed)
    model=Ranker().to(data.device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024.);best=-1.;best_epoch=0;best_state=None;history=[]
    for ep in range(1,epochs+1):
        order=rng.permutation(data.splits['train']);losses=[];t=time.monotonic()
        for start in range(0,len(order),8):
            if time.monotonic()-START>1650:raise RuntimeError('Hard budget reached; incomplete comparison, no adoption')
            b=data.batch(order[start:start+8]);losses.append(step(model,opt,scaler,b,arm,True))
        ranks,_=predict(model,data,data.splits['validation'],arm);score=float(rr(ranks).mean())
        if score>best+1e-12:
            best=score;best_epoch=ep;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        record=dict(epoch=ep,loss=float(np.mean(losses)),validation_mrr25=score,seconds=time.monotonic()-t)
        history.append(record);log(f'{arm}/{seed} '+json.dumps(record))
        write(f'history_{arm}_{seed}.json',history)
    torch.save(dict(state_dict=best_state,arm=arm,seed=seed,best_epoch=best_epoch),OUT/f'model_{arm}_{seed}.pt')
    del model,opt,scaler;torch.cuda.empty_cache()
    return dict(arm=arm,seed=seed,best_epoch=best_epoch,validation_mrr25=best)

def grouped_interval(delta,rows):
    parent=list(range(len(rows)));seen={}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(rows):
        for f in ('formula','scaffold'):
            key=(f,r[f])
            if key in seen:parent[root(i)]=root(seen[key])
            else:seen[key]=i
    _,labels=np.unique([root(i) for i in range(len(rows))],return_inverse=True)
    sums=np.bincount(labels,weights=delta);counts=np.bincount(labels)
    rng=np.random.default_rng(20261029);draw=rng.integers(0,len(sums),(2000,len(sums)))
    samples=sums[draw].sum(1)/counts[draw].sum(1)
    return dict(delta_mrr25=float(delta.mean()),ci95=np.quantile(samples,[.025,.975]).tolist(),
                n_queries=len(rows),n_dependency_groups=len(sums),bootstrap_replicates=2000)

def evaluate(data,selections):
    results={};all_ranks={};all_scores={}
    for arm in ARMS:
        for seed in SEEDS:
            checkpoint=torch.load(OUT/f'model_{arm}_{seed}.pt',map_location='cpu',weights_only=True)
            model=Ranker().to(data.device);model.load_state_dict(checkpoint['state_dict']);data.set_seed(seed)
            for split in ('evaluation','riken_transfer'):
                ix=data.splits[split]
                if not len(ix):continue
                ranks,scores=predict(model,data,ix,arm)
                key=f'{split}_{arm}_{seed}';all_ranks[key]=ranks;all_scores[key]=np.concatenate(scores)
            del model;torch.cuda.empty_cache()
    for split in ('evaluation','riken_transfer'):
        ix=data.splits[split]
        if not len(ix):continue
        for subset in ('all','hard'):
            mask=np.ones(len(ix),bool) if subset=='all' else data.arr['hard'][ix]
            if not mask.any():continue
            rows=[data.panel[i] for i in ix[mask]];arms={};values={}
            for arm in ARMS:
                rankmat=np.stack([all_ranks[f'{split}_{arm}_{s}'][mask] for s in SEEDS])
                values[arm]=rr(rankmat)
                arms[arm]=dict(mrr25=float(values[arm].mean()),per_seed_mrr25=values[arm].mean(1).tolist(),
                               top1=float((rankmat==1).mean()),recall25=float((rankmat<=25).mean()))
            for name in ('heuristic','r1_unordered','r1_ordered'):
                ranks=[]
                for i in ix[mask]:
                    v=data.arr[name][data.offsets[i]:data.offsets[i+1]];t=data.truth[i]
                    ranks.append(1+int(np.sum(np.delete(v,t)>=v[t]-1e-10)))
                ranks=np.array(ranks);values[name]=rr(ranks)[None,:]
                arms[name]=dict(mrr25=float(rr(ranks).mean()),top1=float((ranks==1).mean()),recall25=float((ranks<=25).mean()))
            comps={}
            for base in ('unordered','proxy','random','r1_ordered'):
                diff=values['ordered']-values[base]
                c=grouped_interval(diff.mean(0),rows);c['per_seed_delta']=diff.mean(1).tolist();comps['ordered_minus_'+base]=c
            results[split+'/'+subset]=dict(n=len(rows),arms=arms,comparisons=comps)
            log('RESULT '+split+'/'+subset+' '+json.dumps(results[split+'/'+subset]))
    primary=results['evaluation/all']['comparisons']['ordered_minus_unordered']
    comps=results['evaluation/all']['comparisons']
    gate=dict(primary_ci_positive=primary['ci95'][0]>0,all_three_seeds_positive=all(x>0 for x in primary['per_seed_delta']),
              beats_proxy=comps['ordered_minus_proxy']['delta_mrr25']>0,
              beats_random=comps['ordered_minus_random']['delta_mrr25']>0,
              beats_frozen_r1=comps['ordered_minus_r1_ordered']['delta_mrr25']>0)
    gate['passed']=all(gate.values())
    result=dict(status='COMPLETE',experiment='R2-PEAK-GPU',primary=primary,panels=results,gate=gate,
        selection=selections,oracle_formula=True,not_leaderboard_estimate=True,
        seed_variability='Three seeds reported; bootstrap covers query dependence, not training uncertainty',
        gpu=torch.cuda.get_device_name(0),allocated_gpu_count=torch.cuda.device_count(),used_gpu_index=0,
        torch_version=torch.__version__,numpy_version=np.__version__,elapsed_seconds=time.monotonic()-START,
        input_manifest_sha256=sha(data.path/'input_manifest.json'),kernel_sha256=sha(__file__),
        max_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
    np.savez_compressed(OUT/'ranks.npz',**all_ranks)
    np.savez_compressed(OUT/'scores.npz',**all_scores)
    write('evaluation_ids.json',{s:[data.panel[i] for i in data.splits[s]] for s in ('evaluation','riken_transfer')})
    write('metrics.json',result);log('GATE '+json.dumps(gate));log('COMPLETE')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input');parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args();OUT.mkdir(exist_ok=True,parents=True)
    if (OUT/'metrics.json').exists():raise RuntimeError('Completed output already exists')
    if args.preflight_only:
        device=torch.device('cpu');torch.set_num_threads(1)
    else:
        if not torch.cuda.is_available():raise RuntimeError('GPU required; do not fall back to CPU training')
        device=torch.device('cuda:0');torch.set_num_threads(2)
        torch.backends.cudnn.benchmark=False
        log('GPU '+torch.cuda.get_device_name(0))
    path=Path(args.input) if args.input else next(p.parent for p in Path('/kaggle/input').rglob('input_manifest.json')
        if json.loads(p.read_text()).get('experiment')=='R2-PEAK-GPU')
    data=Data(path,device);preflight(data)
    if args.preflight_only:return
    epochs=benchmark(data);selections=[]
    for seed in SEEDS:
        # Rotate execution order by seed to reduce order/resource bias.
        shift=SEEDS.index(seed)
        for arm in ARMS[shift:]+ARMS[:shift]:
            selections.append(train_one(data,arm,seed,epochs))
            write('selection.json',selections)
    evaluate(data,selections)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        OUT.mkdir(exist_ok=True,parents=True)
        write('failure.json',dict(status='ERROR',error=type(exc).__name__,message=str(exc),elapsed_seconds=time.monotonic()-START))
        raise
