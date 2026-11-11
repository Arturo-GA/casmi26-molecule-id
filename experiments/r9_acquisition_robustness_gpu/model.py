"""R9 spectral-only adaptation with chemically consistent observation corruption."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ.setdefault(name,'2')
import argparse,copy,hashlib,importlib.util,json,math,multiprocessing,random,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ARMS=('clean','quality','quality_views');SEEDS=(8601,8602,8603);BATCH=32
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
def module(path):
    spec=importlib.util.spec_from_file_location('r6frozen',Path(path)/'r6_frozen.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def augment(peaks,metadata,views,arm,generator):
    if arm=='clean':return peaks,metadata,views
    p=peaks.clone().float();m=metadata.clone().float();v=views.clone();valid=(p[:,:,:,2]>0)&v[:,:,None]
    shape=valid.shape;device=p.device
    def rand(size):return torch.rand(size,device=device,generator=generator)
    def normal(size):return torch.randn(size,device=device,generator=generator)
    intensity=p[:,:,:,2].square()
    power=.7+.6*rand(shape[:2]+(1,));noisy=intensity.clamp_min(1e-12).pow(power)*torch.exp(.15*normal(shape))
    keep=valid&(rand(shape)>=.2)
    strongest=torch.topk(intensity,k=5,dim=2).indices
    protect=torch.zeros_like(keep).scatter_(2,strongest,True)&valid;keep=keep|protect
    noisy=noisy*keep;noisy=noisy/noisy.amax(2,keepdim=True).clamp_min(1e-12)
    mz=p[:,:,:,0]*1000*(1+normal(shape).clamp(-3,3)*1e-6)
    precursor=m[:,:,0:1]*1000;neutral=m[:,:,1:2]*1000
    p=torch.stack([mz/1000,mz/precursor.clamp_min(1),noisy.sqrt(),torch.log1p(100*noisy)/math.log(101),
        (precursor-mz)/1000,mz/neutral.clamp_min(1)],-1)*keep[:,:,:,None]
    m[:,:,6]=torch.log1p(keep.sum(2).float())/5
    if arm=='quality_views':
        selected=rand(v.shape).masked_fill(~v,-1).argmax(1)
        drop=(rand((len(v),))<.5)&(v.sum(1)>1)
        v[torch.arange(len(v),device=device)[drop],selected[drop]]=False
    p=p*v[:,:,None,None];m=m*v[:,:,None]
    return p,m,v

class Adapter(nn.Module):
    def __init__(self,env):
        super().__init__();self.spectrum=env.r6.SpectrumEncoder('late');self.aux=nn.Linear(384,2048)
        self.spectrum.load_state_dict(env.spectrum_state);self.aux.load_state_dict(env.aux_state)
    def forward(self,p,m,v):
        raw,_=self.spectrum(p,m,v);return F.normalize(raw.float(),dim=-1),self.aux(raw)

class Env:
    def __init__(self,config,seed,device,small=False):
        self.config=config;self.seed=seed;self.device=device;self.r6=module(config['dependency']);self.data=self.r6.Data(config['data'],device)
        manifest=read(Path(config['dependency'])/'r7_manifest.json');path=Path(config['weights'])/f'model_late_{seed}.pt'
        assert sha(path)==manifest['weights'][path.name]
        ck=torch.load(path,map_location='cpu',weights_only=True)
        self.spectrum_state={k.removeprefix('spectrum.'):v for k,v in ck['state_dict'].items() if k.startswith('spectrum.')}
        self.aux_state={k.removeprefix('aux.'):v for k,v in ck['state_dict'].items() if k.startswith('aux.')}
        self.mol=torch.zeros(self.data.n_mol,384,device=device,dtype=torch.float32)
        cache=Path(config['cache'])/f'molecular_{seed}.npy';cached_meta=cache.with_suffix('.json')
        if not small and cache.exists() and cached_meta.exists():
            pin=read(cached_meta);assert pin['checkpoint_sha256']==sha(path)
            self.mol.copy_(torch.tensor(np.load(cache),device=device));del ck;return
        model=self.r6.Model('late').to(device);model.load_state_dict(ck['state_dict']);model.eval();del ck
        ids=self.data.splits['train'][:8] if small else np.arange(len(self.data.panel))
        flat=np.concatenate([np.arange(self.data.offsets[i],self.data.offsets[i+1]) for i in ids])
        mids=np.unique(np.r_[self.data.a['cand_ids'][flat],self.data.query_mol[ids],self.data.a['negative_ids'][ids].ravel()]);mids=mids[mids>=0]
        with torch.no_grad():
            for start in range(0,len(mids),96):
                part=mids[start:start+96]
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                    self.mol[part]=model.molecules(self.data.fp[part].float(),self.data.graphs(part))
        assert torch.isfinite(self.mol).all()
        if not small:
            cache.parent.mkdir(parents=True,exist_ok=True);np.save(cache,self.mol.cpu().numpy())
            cached_meta.write_text(json.dumps(dict(checkpoint_sha256=sha(path),kernel_sha256=sha(__file__))),encoding='utf-8')
        del model;torch.cuda.empty_cache() if device.type=='cuda' else None
    def training_batch(self,ids,rng,arm,aug):
        p,m,v=self.data.views(ids,rng=rng);p,m,v=augment(p,m,v,arm,aug)
        mids=np.c_[self.data.query_mol[ids],self.data.a['negative_ids'][ids]];valid=mids>=0
        mids=np.where(valid,mids,mids[:,:1])
        return p,m,v,torch.tensor(mids,device=self.device,dtype=torch.long),torch.tensor(valid,device=self.device)

def take_step(model,opt,scaler,env,ids,rng,arm,aug):
    model.train();opt.zero_grad(set_to_none=True);p,m,v,mids,valid=env.training_batch(ids,rng,arm,aug)
    with torch.autocast(device_type=env.device.type,dtype=torch.float16,enabled=env.device.type=='cuda'):
        z,logits=model(p,m,v);local=(z[:,None,:]*env.mol[mids]).sum(-1)/.07
        global_scores=z@env.mol[mids[:,0]].T/.07
        zeros=torch.zeros(len(ids),device=env.device,dtype=torch.long);labels=torch.arange(len(ids),device=env.device)
        loss=F.cross_entropy(local.masked_fill(~valid,-1e4),zeros)+.5*F.cross_entropy(global_scores,labels)
        loss=loss+.1*F.binary_cross_entropy_with_logits(logits,env.data.fp[env.data.query_mol[ids]].float(),pos_weight=env.data.pos_weight)
    update=env.r6.optimizer_step(loss,model,opt,scaler);return float(loss.detach()),update

@torch.inference_mode()
def predict(model,env,ids,stress=False):
    model.eval();zlist=[]
    for start in range(0,len(ids),BATCH):
        part=ids[start:start+BATCH];p,m,v=env.data.views(part)
        if stress:
            pp=[];mm=[];vv=[]
            for j,i in enumerate(part):
                gen=torch.Generator(device=env.device).manual_seed(8800+int(i))
                p1,m1,v1=augment(p[j:j+1],m[j:j+1],v[j:j+1],'quality_views',gen);pp.append(p1);mm.append(m1);vv.append(v1)
            p,m,v=torch.cat(pp),torch.cat(mm),torch.cat(vv)
        with torch.autocast(device_type=env.device.type,dtype=torch.float16,enabled=env.device.type=='cuda'):z,_=model(p,m,v)
        zlist.append(z)
    zs=torch.cat(zlist);flat=np.concatenate([np.arange(env.data.offsets[i],env.data.offsets[i+1]) for i in ids])
    qids=np.repeat(np.arange(len(ids)),env.data.counts[ids]);scores=[]
    for start in range(0,len(flat),4096):
        q=torch.tensor(qids[start:start+4096],device=env.device);mid=torch.tensor(env.data.a['cand_ids'][flat[start:start+4096]],device=env.device,dtype=torch.long)
        scores.append(((zs[q]*env.mol[mid]).sum(-1)/.07).cpu().numpy())
    scores=np.concatenate(scores);ranks=[];offset=0
    for i in ids:
        s=scores[offset:offset+env.data.counts[i]];t=env.data.truth[i]
        ranks.append(1+int(np.sum(np.delete(s,t)>=s[t]-1e-6)) if t>=0 else 10**9);offset+=env.data.counts[i]
    assert np.isfinite(scores).all();return dict(ids=ids,ranks=np.array(ranks,np.int64),scores=scores)

def bundle(model,opt,scaler,env,rng,aug,state):
    return dict(model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),
        rng=env.r6.rng_snapshot(rng,env.device),augmentation_rng=aug.get_state(),progress=copy.deepcopy(state),
        consecutive_amp_overflows=getattr(model,'_consecutive_amp_overflows',0),kernel_sha256=sha(__file__))
def restore(ck,model,opt,scaler,env,rng,aug):
    assert ck['kernel_sha256']==sha(__file__);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler'])
    env.r6.rng_restore(ck['rng'],rng,env.device);aug.set_state(ck['augmentation_rng'].cpu())
    model._consecutive_amp_overflows=ck['consecutive_amp_overflows'];return ck['progress']

def preflight(config,device):
    env=Env(config,8601,device,small=True);ids=env.data.splits['train'][:2];reports={}
    p,m,v=env.data.views(ids);p0,m0,v0=p.clone(),m.clone(),v.clone()
    for arm in ARMS:
        gen=torch.Generator(device=device).manual_seed(8801);ap,am,av=augment(p,m,v,arm,gen)
        assert torch.isfinite(ap).all() and torch.isfinite(am).all() and av.any(1).all()
        valid=ap[:,:,:,2]>0
        assert ((valid.sum(2)>=5)|(~av)).all()
        torch.testing.assert_close(am[av,:6],m[av,:6])
        mz=ap[:,:,:,0]*1000;pr=am[:,:,0,None]*1000
        torch.testing.assert_close(ap[:,:,:,4][valid],((pr-mz)/1000)[valid],atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(ap[:,:,:,3][valid],(torch.log1p(100*ap[:,:,:,2].square())/math.log(101))[valid],atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(p,p0);torch.testing.assert_close(m,m0);torch.testing.assert_close(v,v0)
        seed_all(8801);rng=np.random.default_rng(8801);aug=torch.Generator(device=device).manual_seed(18801)
        model=Adapter(env).to(device);opt=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01)
        scaler=torch.amp.GradScaler(device.type,enabled=device.type=='cuda',init_scale=128.)
        first,update=take_step(model,opt,scaler,env,ids,rng,arm,aug);assert update['updated']
        path=OUT/f'preflight_{arm}.pt';checkpoint(path,bundle(model,opt,scaler,env,rng,aug,dict(epoch=1)))
        expected_loss,_=take_step(model,opt,scaler,env,ids,rng,arm,aug);expected={k:x.detach().cpu().clone() for k,x in model.state_dict().items()}
        other=Adapter(env).to(device);oo=torch.optim.AdamW(other.parameters(),lr=3e-5,weight_decay=.01)
        ss=torch.amp.GradScaler(device.type,enabled=device.type=='cuda',init_scale=128.);rg=np.random.default_rng(1);ag=torch.Generator(device=device)
        ck=torch.load(path,map_location=device,weights_only=False);restore(ck,other,oo,ss,env,rg,ag)
        repeated,_=take_step(other,oo,ss,env,ids,rg,arm,ag)
        assert abs(repeated-expected_loss)<.003
        for k,x in other.state_dict().items():torch.testing.assert_close(x.cpu(),expected[k],atol=.003,rtol=.003)
        model.eval()
        with torch.no_grad():
            z,_=model(p,m,v);zr,_=model(p.flip(2),m,v);torch.testing.assert_close(z,zr,atol=2e-4,rtol=2e-4)
            zs,_=model(p.flip(1),m.flip(1),v.flip(1));torch.testing.assert_close(z,zs,atol=2e-4,rtol=2e-4)
        path.unlink();reports[arm]=dict(loss=first,resume_loss_difference=abs(repeated-expected_loss),parameters=sum(x.numel() for x in model.parameters()))
        del model,opt,scaler,other,oo,ss,ck,expected;torch.cuda.empty_cache() if device.type=='cuda' else None
    assert len({x['parameters'] for x in reports.values()})==1
    save('preflight_'+str(device).replace(':','_')+'.json',dict(status='PASS',device=str(device),arms=reports,chemical_feature_consistency=True))
    log('PREFLIGHT '+str(device)+' PASS '+json.dumps(reports));del env
