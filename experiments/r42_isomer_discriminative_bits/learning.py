from r42_common import *
import numpy as np,torch,math
from torch.nn import functional as F
sys.path.insert(0,str(R34));sys.path.insert(0,str(R32))
import runtime as original
from foundation_model import SpectrumFoundation,make_blocks
os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')
Targets=original.Targets
def settings():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    torch.cuda.set_per_process_memory_fraction(6*1024**3/torch.cuda.get_device_properties(0).total_memory)
class Inputs:
    def __init__(self):self.a={k:np.load(R32/f'data/{k}.npy',mmap_mode='r') for k in ('spectra','offsets','conditions','adduct','instrument')}
    def batch(self,rows,device='cuda'):
        a=self.a;o=a['offsets'];s=[np.array(a['spectra'][o[i]:o[i+1]],copy=True) for i in rows]
        return make_blocks(s,a['conditions'][rows],a['adduct'][rows],a['instrument'][rows],device=device)
def model():
    p=R34/'models/pretrained_best_internal.pt';assert sha(p)==read(HERE/'prepared.json')['source_checkpoint_sha256']
    n=SpectrumFoundation(**read(R34/'config.json')['model']);n.load_state_dict(torch.load(p,map_location='cpu',weights_only=False)['model'])
    n.requires_grad_(True)
    for part in (n.retrieval,n.mask_decoder,n.mask_mass,n.mask_residual,n.mask_intensity):part.requires_grad_(False)
    return n.cuda()
def build():
    cfg=read(HERE/'config.json');original.seed_all(cfg['seed']);nets={a:model() for a in ARMS}
    assert len({original.digest_model(n) for n in nets.values()})==1
    opts={a:torch.optim.AdamW([p for p in n.parameters() if p.requires_grad],**cfg['optimizer']) for a,n in nets.items()}
    total=read(HERE/'prepared.json')['total_steps'];warmup=max(1,int(total*cfg['warmup']));ratio=cfg['min_lr']/cfg['optimizer']['lr']
    def schedule(s):
        if s<warmup:return (s+1)/warmup
        t=min(1.,(s-warmup)/max(1,total-warmup));return ratio+(1-ratio)*.5*(1+math.cos(math.pi*t))
    return nets,opts,{a:torch.optim.lr_scheduler.LambdaLR(o,schedule) for a,o in opts.items()}
def extra_loss(corrected,y,mask):
    # Equal class weight within each query; equal query weight, independent of mask size.
    mean=corrected.reshape(len(y),2,-1).mean(1);positive=mask*y;negative=mask*(1-y)
    np_=positive.sum(1);nn=negative.sum(1)
    pos=(F.softplus(-mean)*positive).sum(1)/np_.clamp_min(1)
    neg=(F.softplus(mean)*negative).sum(1)/nn.clamp_min(1)
    classes=(np_>0).float()+(nn>0).float();assert (classes>0).all()
    return ((pos+neg)/classes).mean()
def update(nets,opts,sched,b,target,contract,focus,random,step):
    cfg=read(HERE/'config.json');records={}
    for a,n in nets.items():
        original.seed_all(cfg['seed']+step);n.train();opts[a].zero_grad(set_to_none=True)
        out=n(b,decode_masked=False);base,terms=original.loss_terms(out,target,contract,cfg)
        _,corrected,_=contract.outputs(out);extra=torch.zeros((),device=base.device)
        if a!='continue':extra=extra_loss(corrected,target['fp'],focus if a=='discriminative_bits' else random)
        loss=base+cfg['extra_weight']*extra;assert torch.isfinite(loss);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_([p for p in n.parameters() if p.requires_grad],cfg['clip'],error_if_nonfinite=True)
        opts[a].step();sched[a].step()
        records[a]=dict(loss=float(loss.detach()),base=float(base.detach()),extra=float(extra.detach()),grad=float(norm),lr=opts[a].param_groups[0]['lr'])
    return records
def metric(s,i):
    if i<0:return np.zeros(4)
    before=int((s>s[i]+1e-6).sum());ties=int((abs(s-s[i])<=1e-6).sum());r=np.arange(before+1,before+ties+1,dtype=float)
    return np.array([np.where(r<=25,1/r,0).mean(),(r==1).mean(),(r<=3).mean(),(r<=25).mean()])
def grouped(raw,keys):
    unique,inv=np.unique(keys,return_inverse=True);v=np.full(len(unique),-np.inf);np.maximum.at(v,inv,raw);return unique,v
def checkpoint(p,x):
    disk();p=Path(p);tmp=p.with_suffix('.tmp');torch.save(x,tmp);os.replace(tmp,p)
@torch.inference_mode()
def internal(nets,data,contract,epoch):
    p=np.load(HERE/'inputs/internal_pairs.npy');b=np.load(HERE/'inputs/internal_bounds.npy');f=loadz(HERE/'inputs/internal_candidates.npz')
    packed=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r');values={a:np.empty((len(p),4096),np.float32) for a in ARMS}
    for n in nets.values():n.eval()
    for lo,hi in zip(b[:-1],b[1:]):
        batch=data.batch(p[lo:hi].reshape(-1))
        for a,n in nets.items():
            _,out,_=contract.outputs(n(batch,decode_masked=False));values[a][lo:hi]=out.reshape(hi-lo,2,-1).mean(1).cpu().numpy()
    op={a:[] for a in ARMS};closed={a:[] for a in ARMS};eligible=[]
    for q in range(len(p)):
        lo,hi=f['offsets'][q:q+2];bits=np.unpackbits(packed[f['rep_ids'][lo:hi]],axis=1).astype(float);same=f['same_formula'][lo:hi]
        sk=np.unique(f['keys'][lo:hi][same]);eligible.append(len(sk)>=2 and f['truth'][q] in sk)
        for a in ARMS:
            raw=bits@np.asarray(values[a][q],float);keys,s=grouped(raw,f['keys'][lo:hi]);hit=np.flatnonzero(keys==f['truth'][q]);op[a].append(metric(s,int(hit[0]) if len(hit) else -1))
            keys,s=grouped(raw[same],f['keys'][lo:hi][same]);hit=np.flatnonzero(keys==f['truth'][q]);closed[a].append(metric(s,int(hit[0]) if len(hit) else -1))
    eligible=np.array(eligible);assert eligible.sum()>500
    report={};arrays={'eligible':eligible}
    for a in ARMS:
        o=np.array(op[a]);c=np.array(closed[a]);arrays[a+'_open']=o;arrays[a+'_conditional']=c
        report[a]=dict(open_mrr=float(o[:,0].mean()),open_top1=float(o[:,1].mean()),conditional_mrr=float(c[eligible,0].mean()),eligible=int(eligible.sum()))
    np.savez_compressed(HERE/f'evaluation/internal_epoch{epoch}.npz',**arrays)
    save(HERE/f'evaluation/internal_epoch{epoch}.json',dict(utc=utc(),epoch=epoch,arms=report))
    return report
