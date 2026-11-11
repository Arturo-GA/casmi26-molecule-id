import sys,copy,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common65 import *
import gpu as old
import numpy as np,torch
from torch.nn import functional as F
from model import Compatibility,LinearCalibration

def load():
    old.old.torch_settings(torch);disk();cfg=read(HERE/'config.json')
    data=old.TrainingData(R32/'data');contract=old.old.Targets()
    encoder=old.SpectrumFoundation(**read(R63/'config.json')['model'])
    path=R63/'models/mass_step2400.pt';assert sha(path)==cfg['encoder_sha256']
    encoder.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model']);encoder.to('cuda').eval().requires_grad_(False)
    torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    g=Compatibility(cfg['width']).to('cuda');heads={'linear':LinearCalibration().to('cuda'),'global':g,'local':copy.deepcopy(g)}
    return cfg,data,contract,encoder,heads

@torch.no_grad()
def encode(encoder,b,contract,owners):
    captured=[]
    hook=encoder.local.register_forward_hook(lambda module,args,output:captured.append(output.detach()))
    try:out=encoder(b,decode_masked=False)
    finally:hook.remove()
    hidden=torch.cat(captured,0);assert len(hidden)==len(b['peaks']);del captured
    tokens=hidden[:,1:][b['peak_mask']]
    samples=b['block_sample'][:,None].expand_as(b['peak_mask'])[b['peak_mask']]
    _,logits,_=contract.outputs(out)
    owners=np.asarray(owners,int);assert len(owners)==len(out['representation'])
    ids=np.unique(owners);assert np.array_equal(ids,np.arange(len(ids)))
    gm=[];gl=[];pl=[];zl=[]
    for i in ids:
        specs=np.flatnonzero(owners==i);global_tokens=out['representation'][torch.as_tensor(specs,device='cuda')]
        local_tokens=tokens[torch.isin(samples,torch.as_tensor(specs,device='cuda'))]
        gm.append(global_tokens.mean(0));gl.append(global_tokens);pl.append(local_tokens)
        zl.append(logits[torch.as_tensor(specs,device='cuda')].mean(0))
    return dict(global_mean=torch.stack(gm),globals=gl,peaks=pl,logits=torch.stack(zl),spectrum_logits=logits,
                peak_count=sum(len(p) for p in pl))

def contexts(features,arm,lo=0,hi=None,local_override=None):
    hi=len(features['globals']) if hi is None else hi
    if arm!='local':return features['globals'][lo:hi]
    p=features['peaks'] if local_override is None else local_override
    return [torch.cat([features['globals'][i],p[i]],0) for i in range(lo,hi)]

def training_target(contract,data,pairs,candidates,positive):
    ids=np.asarray(data.arrays['molecule'][pairs[:,0]],int)
    assert np.array_equal(ids,data.arrays['molecule'][pairs[:,1]])
    assert np.array_equal(candidates[np.arange(len(ids)),positive],ids)
    valid=candidates>=0;assert (contract.role[candidates[valid]]==0).all() and (contract.role[ids]==0).all()
    safe=np.maximum(candidates,0)
    return dict(fp=torch.as_tensor(np.unpackbits(contract.fp[safe],axis=-1).astype(np.float32),device='cuda'),
                valid=torch.as_tensor(valid,device='cuda'),positive=torch.as_tensor(positive,device='cuda'))

def update(heads,opts,features,target,cfg,discarded=False):
    base=torch.einsum('bd,bkd->bk',features['logits'].double(),target['fp'].double());B=len(base);records={}
    for arm,head in heads.items():
        head.train();opts[arm].zero_grad(set_to_none=True);loss_sum=0.;sat=0;count=0
        for lo in range(0,B,cfg['microbatch']):
            hi=min(B,lo+cfg['microbatch']);scores,res=head(target['fp'][lo:hi],features['global_mean'][lo:hi],contexts(features,arm,lo,hi),features['logits'][lo:hi],base[lo:hi])
            loss=F.cross_entropy((scores/10).masked_fill(~target['valid'][lo:hi],-1e9),target['positive'][lo:hi])
            assert torch.isfinite(loss);(cfg['ranking_weight']*loss*(hi-lo)/B).backward()
            loss_sum+=float(loss.detach())*(hi-lo)/B;sat+=int((abs(res.detach())>1.9).sum());count+=res.numel()
        norm=torch.nn.utils.clip_grad_norm_(head.parameters(),1,error_if_nonfinite=True);opts[arm].step()
        records[arm]=dict(ranking_loss=loss_sum,gradient_norm=float(norm),saturation_fraction=sat/count)
    return records
