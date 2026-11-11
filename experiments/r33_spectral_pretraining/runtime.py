from r33_common import *
import random,math
import numpy as np
import torch
from foundation_model import SpectrumFoundation
from training_io import TrainingData
from scientific_objective import r33_loss
from control import AcquisitionOnly

def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def rng_state():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
def restore_rng(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch']);torch.cuda.set_rng_state_all(s['cuda'])

def build(cfg,total_steps,seed):
    seed_all(seed);model=SpectrumFoundation(**cfg['model']).cuda()
    seed_all(seed+1);control=AcquisitionOnly().cuda();seed_all(seed+2)
    # These heads are initialized for later R34 but deliberately unused in R33.
    for module in [model.fingerprint,model.properties]:
        for p in module.parameters():p.requires_grad_(False)
    optimizers=[torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=cfg['optimizer']['lr'],
        weight_decay=cfg['optimizer']['weight_decay'],foreach=False) for net in [model,control]]
    warmup=max(1,int(total_steps*.05));min_ratio=.1
    def schedule(step):
        if step<warmup:return (step+1)/warmup
        progress=min(1.,(step-warmup)/max(1,total_steps-warmup))
        return min_ratio+(1-min_ratio)*.5*(1+math.cos(math.pi*progress))
    schedulers=[torch.optim.lr_scheduler.LambdaLR(opt,schedule) for opt in optimizers]
    return model,control,optimizers,schedulers

def update(model,control,optimizers,schedulers,b,t):
    terms=[]
    for net,opt,sched in zip([model,control],optimizers,schedulers):
        net.train();opt.zero_grad(set_to_none=True);out=net(b,decode_masked=True)
        loss,parts=r33_loss(out,b,t);assert torch.isfinite(loss)
        loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
        opt.step();sched.step();terms.append({**{k:float(v.detach()) for k,v in parts.items()},'gradient_norm':float(norm.detach())})
    return terms

def checkpoint_payload(model,control,opts,scheds,position):
    return dict(model=model.state_dict(),control=control.state_dict(),optimizers=[o.state_dict() for o in opts],
        schedulers=[s.state_dict() for s in scheds],rng=rng_state(),position=position,
        configuration_sha256=sha(HERE/'config.json'),prepared_sha256=sha(HERE/'prepared.json'))

def write_checkpoint(path,payload):
    disk();path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix('.tmp');torch.save(payload,temp);os.replace(temp,path)

def restore(path,model,control,opts,scheds):
    ckpt=torch.load(path,map_location='cpu',weights_only=False)
    assert ckpt['configuration_sha256']==sha(HERE/'config.json') and ckpt['prepared_sha256']==sha(HERE/'prepared.json')
    model.load_state_dict(ckpt['model']);control.load_state_dict(ckpt['control'])
    for opt,s in zip(opts,ckpt['optimizers']):opt.load_state_dict(s)
    for scheduler,s in zip(scheds,ckpt['schedulers']):scheduler.load_state_dict(s)
    restore_rng(ckpt['rng']);return ckpt['position']
