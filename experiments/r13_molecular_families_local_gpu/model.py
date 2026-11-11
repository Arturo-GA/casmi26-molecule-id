import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[name]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import ctypes
ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
import argparse,copy,hashlib,importlib.util,json,math,random,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';INPUT=HERE/'input_external'
SEEDS=(8601,8602,8603);HEADS=('structure','families','metadata','fingerprint');ARMS=('families','metadata','fingerprint','permuted')
GRID=(0.,.05,.10,.20,.35,.50);START=time.monotonic();BATCH=256
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(n,v):
    p=OUT/n;p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8');t.replace(p)
def log(s):print(f'[{time.monotonic()-START:.1f}s] {s}',flush=True)
def stage(name,**kw):save('run_state.json',dict(stage=name,pid=os.getpid(),elapsed_seconds=time.monotonic()-START,updated_unix=time.time(),**kw));log('STAGE '+name+' '+json.dumps(kw))
def checkpoint(p,v):t=p.with_suffix('.tmp');torch.save(v,t);t.replace(p)
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def guard(deadline):
    if time.time()>deadline:raise RuntimeError('R13 runtime deadline; checkpoints preserved')
class Classifier(nn.Module):
    def __init__(self,d,c):
        super().__init__();self.net=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,128),nn.GELU(),nn.Linear(128,c))
    def forward(self,x):return self.net(x)
def loss_fn(logits,y,mask,groups):
    loss=F.binary_cross_entropy_with_logits(logits,y,reduction='none')
    if mask is None:return loss.mean()
    values=[]
    for ids in groups:
        den=mask[:,ids].sum()
        if den>0:values.append((loss[:,ids]*mask[:,ids]).sum()/den)
    assert values;return torch.stack(values).mean()
def train_step(model,opt,x,y,mask,groups):
    model.train();opt.zero_grad(set_to_none=True);loss=loss_fn(model(x),y,mask,groups)
    assert torch.isfinite(loss),'Nonfinite family loss';loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
    return float(loss.detach())
def preflight(device):
    seed_all(13100);model=Classifier(20,7).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001)
    x=torch.randn(12,20,device=device);y=torch.randint(0,2,(12,7),device=device).float();mask=torch.ones_like(y);groups=[torch.arange(7,device=device)]
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(x.flip(0)),model(x).flip(0),atol=1e-5,rtol=1e-5)
        b=loss_fn(model(x),y,mask,groups);m=mask.clone();m[:,-1]=0;changed=y.clone();changed[:,-1]=1-changed[:,-1]
        torch.testing.assert_close(loss_fn(model(x),changed,m,groups),loss_fn(model(x),y,m,groups),atol=0,rtol=0)
    train_step(model,opt,x,y,mask,groups);p=OUT/'preflight.pt'
    checkpoint(p,dict(model=model.state_dict(),optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device)))
    a=train_step(model,opt,x,y,mask,groups);expected=copy.deepcopy(model.state_dict())
    other=Classifier(20,7).to(device);o=torch.optim.AdamW(other.parameters(),lr=.001);ck=torch.load(p,map_location=device,weights_only=True)
    other.load_state_dict(ck['model']);o.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['cpu_rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu(),device)
    b=train_step(other,o,x,y,mask,groups);assert abs(a-b)<1e-6
    for k,v in other.state_dict().items():torch.testing.assert_close(v,expected[k],atol=1e-6,rtol=1e-6)
    p.unlink();save('gpu_preflight.json',dict(status='PASS',device=str(device),resume_next_loss_difference=abs(a-b),invariants=['row_order','masked_annotation']))
    log('GPU PREFLIGHT PASS')
@torch.inference_mode()
def validation_loss(model,x,y,mask,groups,ids):
    model.eval();total=0.;n=0
    for start in range(0,len(ids),512):
        take=ids[start:start+512];v=loss_fn(model(x[take]),y[take],mask[take] if mask is not None else None,groups);total+=float(v)*len(take);n+=len(take)
    return total/n
def fit_head(name,seed,x,y,mask,groups,fit,val,deadline):
    seed_all(seed+13000);rng=np.random.default_rng(seed+13000);model=Classifier(x.shape[1],y.shape[1]).to(x.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    mean=x[fit].mean(0);std=x[fit].std(0).clamp_min(.05);x=(x-mean)/std
    best=float('inf');bad=0;history=[];best_epoch=0;start_epoch=1;tag=f'{name}_{seed}';last=OUT/f'last_{tag}.pt'
    if last.exists():
        ck=torch.load(last,map_location=x.device,weights_only=False);assert ck['kernel_sha256']==sha(__file__)
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);rng.bit_generator.state=ck['rng'];torch.set_rng_state(ck['cpu_rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu(),x.device)
        best=ck['best'];bad=ck['bad'];history=ck['history'];best_epoch=ck['best_epoch'];start_epoch=ck['epoch']+1
    for epoch in range(start_epoch,61):
        t=time.monotonic();order=rng.permutation(fit.cpu().numpy());trainloss=0.;steps=0
        for start in range(0,len(order),BATCH):
            guard(deadline);ids=torch.tensor(order[start:start+BATCH],device=x.device)
            trainloss+=train_step(model,opt,x[ids],y[ids],mask[ids] if mask is not None else None,groups);steps+=1
        value=validation_loss(model,x,y,mask,groups,val)
        if value<best-1e-7:
            best=value;bad=0;best_epoch=epoch
            checkpoint(OUT/f'model_{tag}.pt',dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},mean=mean.cpu(),std=std.cpu(),input_dim=x.shape[1],output_dim=y.shape[1],epoch=epoch,name=name,seed=seed,kernel_sha256=sha(__file__)))
        else:bad+=1
        row=dict(epoch=epoch,train_bce=trainloss/steps,validation_bce=value,seconds=time.monotonic()-t);history.append(row)
        save(f'history_{tag}.json',history)
        checkpoint(last,dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=copy.deepcopy(rng.bit_generator.state),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(x.device),
            kernel_sha256=sha(__file__),epoch=epoch,best=best,best_epoch=best_epoch,bad=bad,history=history))
        if epoch==1 or epoch%5==0:log('EPOCH '+tag+' '+json.dumps(row))
        if epoch>=10 and bad>=8:break
    save(f'selection_{tag}.json',dict(name=name,seed=seed,best_epoch=best_epoch,epochs_run=len(history),validation_bce=best,parameters=sum(p.numel() for p in model.parameters())))
    del model,opt,x;torch.cuda.empty_cache()
def load_head(name,seed,device):
    ck=torch.load(OUT/f'model_{name}_{seed}.pt',map_location=device,weights_only=True);assert ck['kernel_sha256']==sha(__file__)
    model=Classifier(ck['input_dim'],ck['output_dim']).to(device);model.load_state_dict(ck['state_dict']);model.eval()
    return model,ck['mean'],ck['std']
@torch.inference_mode()
def probabilities(head,x):
    model,mean,std=head;out=[]
    for start in range(0,len(x),1024):out.append(model((x[start:start+1024].float()-mean)/std).sigmoid())
    return torch.cat(out)
