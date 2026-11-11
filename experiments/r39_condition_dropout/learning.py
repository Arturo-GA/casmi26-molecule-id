"""Paired supervised continuation; source R34 losses and statistics are read-only."""
import sys,copy,math,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r39_common import *
import numpy as np,torch
sys.path.insert(0,str(R34));sys.path.insert(0,str(R32))
import runtime as r34_runtime
from foundation_model import SpectrumFoundation,make_blocks
from r34_common import torch_settings
os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')
Targets=r34_runtime.Targets
digest=r34_runtime.digest_model

class Inputs:
    def __init__(self):
        self.a={k:np.load(R32/f'data/{k}.npy',mmap_mode='r') for k in ('spectra','offsets','conditions','adduct','instrument','molecule')}
    def batch(self,rows,device='cuda'):
        a=self.a;o=a['offsets'];s=[np.array(a['spectra'][o[i]:o[i+1]],copy=True) for i in rows]
        return make_blocks(s,a['conditions'][rows],a['adduct'][rows],a['instrument'][rows],device=device)

def masked(b,codes):
    codes=torch.as_tensor(codes,device=b['conditions'].device).repeat_interleave(2)
    assert len(codes)==len(b['conditions'])
    c=dict(b);c['conditions']=b['conditions'].clone();c['instrument']=b['instrument'].clone()
    c['conditions'][(codes==1)|(codes==3),1:5]=0
    c['instrument'][(codes==2)|(codes==3)]=0
    return c

def make_model():
    net=SpectrumFoundation(**read(R34/'config.json')['model'])
    path=R34/'models/pretrained_best_internal.pt'
    assert sha(path)==read(HERE/'prepared.json')['source_checkpoint_sha256']
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'])
    net.requires_grad_(True)
    for module in (net.retrieval,net.mask_decoder,net.mask_mass,net.mask_residual,net.mask_intensity):module.requires_grad_(False)
    return net.cuda()

def build():
    cfg=read(HERE/'config.json');total=read(HERE/'prepared.json')['total_steps']
    r34_runtime.seed_all(cfg['seed']);nets={a:make_model() for a in ARMS}
    assert digest(nets[ARMS[0]])==digest(nets[ARMS[1]])
    opts={a:torch.optim.AdamW([p for p in n.parameters() if p.requires_grad],**cfg['optimizer']) for a,n in nets.items()}
    warmup=max(1,int(total*cfg['warmup_fraction']));minimum=cfg['min_lr']/cfg['optimizer']['lr']
    def schedule(s):
        if s<warmup:return (s+1)/warmup
        progress=min(1.,(s-warmup)/max(1,total-warmup));return minimum+(1-minimum)*.5*(1+math.cos(math.pi*progress))
    schedulers={a:torch.optim.lr_scheduler.LambdaLR(o,schedule) for a,o in opts.items()}
    return nets,opts,schedulers

def update(nets,opts,schedulers,b,target,contract,codes,step):
    cfg=read(HERE/'config.json');records={}
    for a,net in nets.items():
        r34_runtime.seed_all(cfg['seed']+step)
        inputs=masked(b,codes) if a=='condition_dropout' else b
        net.train();opt=opts[a];opt.zero_grad(set_to_none=True)
        out=net(inputs,decode_masked=False);loss,terms=r34_runtime.loss_terms(out,target,contract,cfg)
        assert torch.isfinite(loss);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
        opt.step();schedulers[a].step()
        records[a]=dict(loss=float(loss.detach()),**{k:float(v.detach()) for k,v in terms.items()},gradient_norm=float(norm.detach()),lr=opt.param_groups[0]['lr'])
    return records

def write_checkpoint(path,value):
    disk();path=Path(path);tmp=path.with_suffix('.tmp');torch.save(value,tmp);os.replace(tmp,path)

def checkpoint(nets,opts,schedulers,position):
    return dict(models={a:n.state_dict() for a,n in nets.items()},optimizers={a:o.state_dict() for a,o in opts.items()},
        schedulers={a:s.state_dict() for a,s in schedulers.items()},rng=r34_runtime.rng_state(),position=position,
        config_sha256=sha(HERE/'config.json'),prepared_sha256=sha(HERE/'prepared.json'))

def restore(path,nets,opts,schedulers):
    c=torch.load(path,map_location='cpu',weights_only=False)
    assert c['config_sha256']==sha(HERE/'config.json') and c['prepared_sha256']==sha(HERE/'prepared.json')
    for a in nets:
        nets[a].load_state_dict(c['models'][a]);opts[a].load_state_dict(c['optimizers'][a]);schedulers[a].load_state_dict(c['schedulers'][a])
    r34_runtime.restore_rng(c['rng']);return c['position']

def rank_metrics(scores,index):
    if index<0:return np.zeros(4)
    x=scores[index];before=int((scores>x+1e-6).sum());ties=int((abs(scores-x)<=1e-6).sum());r=np.arange(before+1,before+ties+1,dtype=float)
    return np.array([np.where(r<=25,1/r,0).mean(),(r<=1).mean(),(r<=3).mean(),(r<=25).mean()])

@torch.inference_mode()
def internal_evaluate(nets,data,contract,epoch):
    pairs=np.load(HERE/'inputs/internal_pairs.npy');bounds=np.load(HERE/'inputs/internal_bounds.npy')
    feature=load_npz(HERE/'inputs/internal_candidates.npz');packed=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r')
    logits={(a,m):np.empty((len(pairs),4096),np.float32) for a in ARMS for m in ('original','hide_both')}
    for n in nets.values():n.eval()
    for lo,hi in zip(bounds[:-1],bounds[1:]):
        b=data.batch(pairs[lo:hi].reshape(-1));hidden=masked(b,np.full(hi-lo,3))
        for a,net in nets.items():
            for m,inputs in (('original',b),('hide_both',hidden)):
                _,value,_=contract.outputs(net(inputs,decode_masked=False));logits[a,m][lo:hi]=value.reshape(hi-lo,2,-1).mean(1).cpu().numpy()
    metrics={k:[] for k in logits}
    for q in range(len(pairs)):
        lo,hi=feature['offsets'][q:q+2];bits=np.unpackbits(packed[feature['rep_ids'][lo:hi]],axis=1).astype(float)
        keys,inv=np.unique(feature['keys'][lo:hi],return_inverse=True);hit=np.flatnonzero(keys==feature['truth'][q]);true=int(hit[0]) if len(hit) else -1
        for k,value in logits.items():
            raw=bits@np.asarray(value[q],float);scores=np.full(len(keys),-np.inf);np.maximum.at(scores,inv,raw);metrics[k].append(rank_metrics(scores,true))
    directory=HERE/'evaluation/internal';directory.mkdir(exist_ok=True);files={};reports={}
    for (a,m),array in logits.items():
        p=directory/f'epoch{epoch:02d}_{a}_{m}.npy';np.save(p,array);files[p.name]=sha(p)
    per={a+'__'+m:np.array(value) for (a,m),value in metrics.items()}
    p=directory/f'epoch{epoch:02d}_metrics.npz';np.savez_compressed(p,**per);files[p.name]=sha(p)
    for a in ARMS:
        clean=per[a+'__original'];hidden=per[a+'__hide_both']
        reports[a]=dict(clean_mrr=float(clean[:,0].mean()),hidden_mrr=float(hidden[:,0].mean()),objective=float((clean[:,0].mean()+hidden[:,0].mean())/2),
            clean_top1=float(clean[:,1].mean()),hidden_top1=float(hidden[:,1].mean()))
    result=dict(utc=utc(),epoch=epoch,queries=len(pairs),arms=reports,files=files,model_digests={a:digest(n) for a,n in nets.items()})
    save(directory/f'epoch{epoch:02d}.json',result);return result
