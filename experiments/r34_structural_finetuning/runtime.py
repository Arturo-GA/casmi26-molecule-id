from r34_common import *
import random,math,copy
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from foundation_model import SpectrumFoundation
from training_io import TrainingData

def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def rng_state():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
def restore_rng(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch']);torch.cuda.set_rng_state_all(s['cuda'])
def digest_model(net):
    h=hashlib.sha256()
    for key,v in net.state_dict().items():h.update(key.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class AcquisitionStructural(nn.Module):
    def __init__(self,fp,properties):
        super().__init__();self.net=nn.Sequential(nn.Linear(22,320),nn.GELU(),nn.Linear(320,320),nn.GELU(),nn.LayerNorm(320))
        self.fingerprint=copy.deepcopy(fp);self.properties=copy.deepcopy(properties)
    def forward(self,b,decode_masked=False):
        x=torch.cat([b['conditions'],F.one_hot(b['adduct'],11).float(),F.one_hot(b['instrument'],5).float()],-1)
        z=self.net(x);return dict(fingerprint_logits=self.fingerprint(z),property_values=self.properties(z),representation=z)

class Targets:
    def __init__(self,device='cuda'):
        self.stats=read(HERE/'inputs/target_statistics.json');self.device=device
        self.fp=np.load(R32/'data/fingerprints_train.npy',mmap_mode='r');self.prop=np.load(R32/'data/properties_train.npy',mmap_mode='r')
        self.role=np.load(HERE/'inputs/identity_role.npy')
        self.weight=torch.tensor(self.stats['positive_weight'],device=device,dtype=torch.float32)
        self.prior=torch.logit(torch.tensor(self.stats['fp_frequency'],device=device,dtype=torch.float32))
        self.fp_active=torch.tensor(self.stats['fp_active'],device=device,dtype=torch.bool)
        self.prop_active=torch.tensor(self.stats['property_active'],device=device,dtype=torch.bool)
    def get(self,ids,negatives=None,require_fit=False):
        ids=np.asarray(ids,int)
        if require_fit:assert (self.role[ids]==0).all()
        y=np.unpackbits(self.fp[ids],axis=1).astype(np.float32)
        z=(np.log1p(self.prop[ids])-np.array(self.stats['property_mean']))/np.array(self.stats['property_std'])
        result=dict(fp=torch.tensor(y,device=self.device),properties=torch.tensor(z,dtype=torch.float32,device=self.device))
        if negatives is not None:
            assert negatives.shape==(len(ids),8);valid=negatives>=0
            if require_fit:assert (self.role[negatives[valid]]==0).all()
            candidates=np.c_[ids,negatives];mask=candidates>=0;safe=np.maximum(candidates,0)
            bits=np.unpackbits(self.fp[safe],axis=-1).astype(np.float32)
            result.update(candidates=torch.tensor(bits,device=self.device),candidate_valid=torch.tensor(mask,device=self.device),
                has_rival=torch.tensor(valid.any(1),device=self.device))
        return result
    def outputs(self,out):
        weighted=torch.where(self.fp_active,out['fingerprint_logits'],self.prior+self.weight.log())
        props=torch.where(self.prop_active,out['property_values'],torch.zeros_like(out['property_values']))
        return weighted,weighted-self.weight.log(),props

def make_heads(cfg,stats):
    seed_all(cfg['seed']);w=cfg['model']['width'];n=cfg['model']['properties']
    fp=nn.Sequential(nn.Linear(w,w*2),nn.GELU(),nn.Linear(w*2,4096));prop=nn.Sequential(nn.Linear(w,w),nn.GELU(),nn.Linear(w,n))
    for head in [fp,prop]:
        for layer in head:
            if isinstance(layer,nn.Linear):nn.init.xavier_uniform_(layer.weight);nn.init.zeros_(layer.bias)
        nn.init.zeros_(head[-1].weight)
    frequency=torch.tensor(stats['fp_frequency'],dtype=torch.float32);weight=torch.tensor(stats['positive_weight'],dtype=torch.float32)
    with torch.no_grad():fp[-1].bias.copy_(torch.logit(frequency)+weight.log())
    return fp,prop

def build(cfg,total_steps,device='cuda'):
    stats=read(HERE/'inputs/target_statistics.json');fp,props=make_heads(cfg,stats)
    nets={};final=torch.load(R33/'models/best_development.pt',map_location='cpu',weights_only=False)
    initial=torch.load(R33/'models/initial.pt',map_location='cpu',weights_only=False)
    for arm,weights in [('pretrained',final['model']),('scratch',initial['model'])]:
        net=SpectrumFoundation(**cfg['model']);net.load_state_dict(weights)
        net.fingerprint=copy.deepcopy(fp);net.properties=copy.deepcopy(props)
        for module in [net.retrieval,net.mask_decoder,net.mask_mass,net.mask_residual,net.mask_intensity]:
            for p in module.parameters():p.requires_grad_(False)
        nets[arm]=net.to(device)
    control=AcquisitionStructural(fp,props);control.net.load_state_dict({k[4:]:v for k,v in final['control'].items() if k.startswith('net.')})
    nets['acquisition']=control.to(device);del final,initial
    opts={a:torch.optim.AdamW([p for p in n.parameters() if p.requires_grad],lr=cfg['optimizer']['lr'],weight_decay=cfg['optimizer']['weight_decay'],foreach=False) for a,n in nets.items()}
    warmup=max(1,int(total_steps*cfg['warmup_fraction']));ratio=cfg['min_lr']/cfg['optimizer']['lr']
    def schedule(step):
        if step<warmup:return (step+1)/warmup
        progress=min(1.,(step-warmup)/max(1,total_steps-warmup));return ratio+(1-ratio)*.5*(1+math.cos(math.pi*progress))
    scheds={a:torch.optim.lr_scheduler.LambdaLR(o,schedule) for a,o in opts.items()}
    seed_all(cfg['seed']+10);return nets,opts,scheds

def loss_terms(out,target,contract,cfg):
    weighted,corrected,props=contract.outputs(out);n=len(target['fp']);assert len(weighted)==2*n
    y=target['fp'].repeat_interleave(2,dim=0);p=target['properties'].repeat_interleave(2,dim=0)
    fp=F.binary_cross_entropy_with_logits(weighted[:,contract.fp_active],y[:,contract.fp_active],pos_weight=contract.weight[contract.fp_active])
    structural=F.smooth_l1_loss(props[:,contract.prop_active],p[:,contract.prop_active])
    mean_logits=corrected.reshape(n,2,-1).mean(1)
    scores=torch.einsum('bd,bkd->bk',mean_logits,target['candidates'])/cfg['ranking_temperature']
    scores=scores.masked_fill(~target['candidate_valid'],-1e9)
    ce=F.cross_entropy(scores,torch.zeros(n,dtype=torch.long,device=scores.device),reduction='none')
    rank=(ce*target['has_rival']).mean()
    return fp+structural+cfg['ranking_weight']*rank,dict(fingerprint=fp,properties=structural,ranking=rank)

def update(nets,opts,scheds,b,target,contract,cfg,step,technical_lr=None):
    records={}
    for arm,net in nets.items():
        # Identical dropout seeds across the spectral arms; no input ordering signal.
        torch.manual_seed(cfg['seed']+step);torch.cuda.manual_seed_all(cfg['seed']+step)
        net.train();opt=opts[arm];opt.zero_grad(set_to_none=True)
        if technical_lr is not None:
            for g in opt.param_groups:g['lr']=technical_lr
        out=net(b,decode_masked=False);loss,terms=loss_terms(out,target,contract,cfg);assert torch.isfinite(loss)
        loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],cfg['gradient_clip'],error_if_nonfinite=True)
        opt.step()
        if technical_lr is None:scheds[arm].step()
        records[arm]=dict(total=float(loss.detach()),**{k:float(v.detach()) for k,v in terms.items()},gradient_norm=float(norm.detach()))
    return records

def payload(nets,opts,scheds,position):
    return dict(models={a:n.state_dict() for a,n in nets.items()},optimizers={a:o.state_dict() for a,o in opts.items()},
        schedulers={a:s.state_dict() for a,s in scheds.items()},rng=rng_state(),position=position,
        config_sha256=sha(HERE/'config.json'),prepared_sha256=sha(HERE/'prepared.json'))
def write_checkpoint(path,value):
    disk();path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');torch.save(value,tmp);os.replace(tmp,path)
def restore(path,nets,opts,scheds):
    ckpt=torch.load(path,map_location='cpu',weights_only=False)
    assert ckpt['config_sha256']==sha(HERE/'config.json') and ckpt['prepared_sha256']==sha(HERE/'prepared.json')
    for a in nets:
        nets[a].load_state_dict(ckpt['models'][a]);opts[a].load_state_dict(ckpt['optimizers'][a]);scheds[a].load_state_dict(ckpt['schedulers'][a])
    restore_rng(ckpt['rng']);return ckpt['position']
