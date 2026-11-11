"""Technical weights only: learning, CPU parity, exact resume, full peaks and timing."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r34_common import *
from runtime import *
import traceback,gc

@torch.no_grad()
def diagnostic(nets,b,target,contract,cfg):
    result={}
    for arm,net in nets.items():
        net.eval();out=net(b,decode_masked=False);loss,parts=loss_terms(out,target,contract,cfg)
        _,logits,_=contract.outputs(out);scores=torch.einsum('bd,bkd->bk',logits.reshape(8,2,-1).mean(1),target['candidates'])/cfg['ranking_temperature']
        scores=scores.masked_fill(~target['candidate_valid'],-1e9)
        result[arm]=dict(loss=float(loss),parts={k:float(v) for k,v in parts.items()},top1=int((scores.argmax(1)==0).sum()),queries=8)
    return result

def main():
    assert not (HERE/'checks/smoke.json').exists();assert read(HERE/'checks/input_audit.json')['status']=='PASS_R34_INPUT_AUDIT'
    start=time.monotonic();torch_settings(torch);cfg=read(HERE/'config.json');prep=read(HERE/'prepared.json');data=TrainingData(R32/'data');contract=Targets()
    state('TECHNICAL_GPU_PREFLIGHT',active_process=True,pid=os.getpid());nets,opts,scheds=build(cfg,prep['total_steps'])
    p=np.load(HERE/'checks/technical_pairs.npy');neg=np.load(HERE/'checks/technical_negatives.npy');ids=np.asarray(data.arrays['molecule'][p[:,0]])
    b,_=data.batch(p.reshape(-1),device='cuda',require_fit=True);target=contract.get(ids,neg,require_fit=True)
    backbone_before={a:nets[a].peak_input[0].weight.detach().clone() for a in ['pretrained','scratch']}
    initial=diagnostic(nets,b,target,contract,cfg);print('INITIAL',json.dumps(initial),flush=True)
    for step in range(192):
        update(nets,opts,scheds,b,target,contract,cfg,step,technical_lr=.001)
        if (step+1)%32==0:print('TECHNICAL_LEARNING',step+1,json.dumps(diagnostic(nets,b,target,contract,cfg)),flush=True)
    learned=diagnostic(nets,b,target,contract,cfg)
    for arm in ['pretrained','scratch']:
        assert learned[arm]['loss']<initial[arm]['loss']*.7,(arm,learned[arm],initial[arm])
        assert learned[arm]['top1']>=7,(arm,'technical same-formula learning insufficient')
        assert not torch.equal(backbone_before[arm],nets[arm].peak_input[0].weight)
    # Metadata control must be exactly invariant to any observed-peak replacement.
    with torch.no_grad():
        poisoned={**b,'peaks':torch.ones_like(b['peaks'])*123.};c=nets['acquisition'];c.eval()
        torch.testing.assert_close(c(b)['fingerprint_logits'],c(poisoned)['fingerprint_logits'],rtol=0,atol=0)
        out=nets['pretrained'].eval()(b);_,logits,_=contract.outputs(out)
        scores=torch.einsum('bd,bkd->bk',logits.reshape(8,2,-1).mean(1),target['candidates'])/cfg['ranking_temperature']
        scores=scores.masked_fill(~target['candidate_valid'],-1e9);perm=torch.tensor([4,1,8,0,6,2,5,3,7],device='cuda')
        a=F.cross_entropy(scores,torch.zeros(8,dtype=torch.long,device='cuda'))
        z=F.cross_entropy(scores[:,perm],torch.full((8,),3,dtype=torch.long,device='cuda'));torch.testing.assert_close(a,z,rtol=1e-5,atol=1e-6)
    parity={};cb,_=data.batch(p.reshape(-1),device='cpu',require_fit=True)
    for arm in ['pretrained','scratch']:
        net=nets[arm].eval();cpu=copy.deepcopy(net).cpu().eval()
        with torch.no_grad():
            left=net(b);right=cpu(cb);errors={}
            for key in ['fingerprint_logits','property_values']:
                torch.testing.assert_close(left[key].cpu(),right[key],rtol=1e-4,atol=2e-3)
                errors[key]=float((left[key].cpu()-right[key]).abs().max())
        parity[arm]=errors;del cpu,left,right
    path=HERE/'checks/technical_resume.pt';write_checkpoint(path,payload(nets,opts,scheds,dict(step=192,technical_only=True)))
    first=update(nets,opts,scheds,b,target,contract,cfg,192,technical_lr=.001);hashes={a:digest_model(n) for a,n in nets.items()}
    position=restore(path,nets,opts,scheds);assert position['step']==192
    second=update(nets,opts,scheds,b,target,contract,cfg,192,technical_lr=.001)
    assert first==second and hashes=={a:digest_model(n) for a,n in nets.items()}
    del b,target,cb;gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    pairs=np.load(HERE/'inputs/train_pairs.npy',mmap_mode='r');negatives=np.load(HERE/'inputs/train_negatives.npy',mmap_mode='r')
    j=prep['worst_pair_position'];worst=pairs[0,j:j+1];wb,_=data.batch(worst.reshape(-1),device='cuda',require_fit=True)
    wt=contract.get(np.asarray(data.arrays['molecule'][worst[:,0]]),negatives[0,j:j+1],require_fit=True)
    assert int(wb['peak_mask'].sum())==prep['worst_pair_peaks']
    update(nets,opts,scheds,wb,wt,contract,cfg,193);torch.cuda.synchronize();del wb,wt
    bounds=np.load(HERE/'inputs/train_boundaries_0.npy');selection=np.random.default_rng(340341).choice(len(bounds)-1,128,replace=False);durations=[]
    for k,bi in enumerate(selection):
        torch.cuda.synchronize();t0=time.perf_counter();lo,hi=bounds[bi:bi+2];rows=pairs[0,lo:hi]
        b,_=data.batch(rows.reshape(-1),device='cuda',require_fit=True);t=contract.get(np.asarray(data.arrays['molecule'][rows[:,0]]),negatives[0,lo:hi],require_fit=True)
        update(nets,opts,scheds,b,t,contract,cfg,194+k);torch.cuda.synchronize();durations.append(time.perf_counter()-t0);del b,t
        if (k+1)%32==0:print('BENCHMARK',k+1,'mean_seconds',float(np.mean(durations)),flush=True)
    assert torch.cuda.max_memory_allocated()<6*1024**3
    result=dict(status='PASS_R34_GPU_PREFLIGHT',utc=utc(),seconds=time.monotonic()-start,initial=initial,trained=learned,
        cpu_gpu_errors=parity,backbones_updated=True,metadata_peak_invariance=True,candidate_permutation_invariance=True,exact_resume=True,
        worst_pair_peaks=prep['worst_pair_peaks'],benchmark_steps=128,seconds_per_paired_step=float(np.mean(durations)),
        projected_training_hours=float(np.mean(durations)*prep['total_steps']/3600),
        parameters={a:dict(total=sum(p.numel() for p in n.parameters()),trainable=sum(p.numel() for p in n.parameters() if p.requires_grad)) for a,n in nets.items()},
        peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
        code_sha256=sha(Path(__file__)),runtime_sha256=sha(HERE/'runtime.py'),config_sha256=sha(HERE/'config.json'),
        prepared_sha256=sha(HERE/'prepared.json'),technical_weights_not_reusable_for_science=True,confirmation_access=False)
    save(HERE/'checks/smoke.json',result);state('PREFLIGHT_PASSED_PENDING_FREEZE',active_process=False,pid=None)
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:state('PREFLIGHT_ERROR',active_process=False,pid=None,error=repr(exc),traceback=traceback.format_exc());raise
