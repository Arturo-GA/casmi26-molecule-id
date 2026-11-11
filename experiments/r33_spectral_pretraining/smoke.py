"""Check the actual R33 trainer components before starting the scientific run."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r33_common import *
import traceback,gc,numpy as np,torch
from runtime import *
from evaluation import per_query,evaluate,model_hash,TERMS

def boundaries(pairs,lengths):
    result=[0];used=0;blocks=0
    for i,pair in enumerate(pairs):
        size=int(((lengths[pair]+127)//128).sum())
        if used and (used==16 or blocks+size>128):result.append(i);used=0;blocks=0
        used+=1;blocks+=size
    return np.array(result+[len(pairs)],np.int64)

def main():
    output=HERE/'checks/smoke.json';assert not output.exists();(HERE/'checks').mkdir(exist_ok=True)
    started=time.monotonic();state('SMOKE_RUNNING',active_process=True,pid=os.getpid())
    prepared=read(HERE/'prepared.json');cfg=read(HERE/'config.json')
    for path,digest in prepared['files'].items():assert sha(HERE/path)==digest,path
    assert prepared['config_sha256']==sha(HERE/'config.json')
    torch_settings(torch);data=TrainingData(R32/'data')
    pairs=np.load(HERE/'inputs/train_pairs.npy',mmap_mode='r');dev=np.load(HERE/'inputs/development_pairs.npy')
    groups=read(HERE/'inputs/groups.json');assert len(groups)==4096
    assert sum(v['close'] for v in groups.values())==258 and sum(v['rare'] for v in groups.values())==129
    expected=set(data.arrays['molecule'][data.fit].tolist())
    for p in pairs:
        assert set(data.arrays['molecule'][p[:,0]].tolist())==expected
        assert np.array_equal(data.arrays['molecule'][p[:,0]],data.arrays['molecule'][p[:,1]])
        assert (data.arrays['role'][p]==0).all()
    model,control,opts,scheds=build(cfg,prepared['total_steps'],cfg['seed']+1000)
    assert sum(p.numel() for p in model.parameters())==16417911
    bounds=np.load(HERE/'inputs/train_boundaries_0.npy');rows=pairs[0,bounds[0]:bounds[1]].reshape(-1)
    b,t=data.batch(rows,device='cuda',masked=True,seed=3301,require_fit=True)
    control.eval()
    with torch.no_grad():
        original=control(b);poison={k:v.clone() for k,v in b.items()};poison['peaks'][:,:,0]+=17;poison['peaks'][:,:,1]*=.01
        changed=control(poison)
        for key in original:assert torch.equal(original[key],changed[key]),key
        out=model(b,decode_masked=True);_,terms=r33_loss(out,b,t)
        values=per_query(out,b,t).mean(0)
        for i,key in enumerate(TERMS):torch.testing.assert_close(values[i],terms[key],rtol=2e-5,atol=2e-5)
    del original,changed,poison,out,b,t;model.train();control.train()
    all_pairs=pairs.reshape(-1,2);worst=all_pairs[np.argmax(data.lengths[all_pairs].sum(1))]
    torch.cuda.reset_peak_memory_stats();b,t=data.batch(worst,device='cuda',masked=True,seed=3302,require_fit=True)
    worst_peaks=int(b['peak_mask'].sum());update(model,control,opts,scheds,b,t)
    worst_allocated=torch.cuda.max_memory_allocated()/1024**3;worst_reserved=torch.cuda.max_memory_reserved()/1024**3
    del b,t;gc.collect();torch.cuda.empty_cache()
    def steps(batch_indices):
        losses=[]
        for bi in batch_indices:
            rows=pairs[0,bounds[bi]:bounds[bi+1]].reshape(-1)
            b,t=data.batch(rows,device='cuda',masked=True,seed=3310+bi,require_fit=True)
            losses.append(update(model,control,opts,scheds,b,t))
        return losses
    steps([0,1]);path=HERE/'checks/technical_only_resume.pt'
    position=dict(epoch=0,batch_index=2,technical_only=True)
    write_checkpoint(path,checkpoint_payload(model,control,opts,scheds,position))
    reference=steps([2,3]);hashes=(model_hash(model),model_hash(control));schedulers=[s.state_dict() for s in scheds]
    restored=restore(path,model,control,opts,scheds);assert restored==position
    replay=steps([2,3]);assert reference==replay and hashes==(model_hash(model),model_hash(control))
    assert schedulers==[s.state_dict() for s in scheds]
    subset=dev[:32];evaluation=evaluate(model,control,data,subset,boundaries(subset,data.lengths),HERE/'checks','technical_development',groups,np.load(HERE/'inputs/mass_prior.npy'))
    assert evaluation['strata']['all']['identities']==32
    times=[]
    for bi in range(100):
        torch.cuda.synchronize();t0=time.perf_counter();steps([bi]);torch.cuda.synchronize();times.append(time.perf_counter()-t0)
    result=dict(status='PASS_R33_SMOKE',utc=utc(),seconds=time.monotonic()-started,
        main_parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        control_parameters=sum(p.numel() for p in control.parameters()),complete_identity_plans_verified=True,
        acquisition_control_ignores_peaks=True,evaluation_loss_matches_training=True,
        exact_resume_both_models_and_optimizers=True,worst_pair_peaks=worst_peaks,
        worst_pair_allocated_gib=worst_allocated,worst_pair_reserved_gib=worst_reserved,
        benchmark_steps=100,benchmark_seconds=sum(times),seconds_per_step=sum(times)/100,
        projected_step_hours=(sum(times)/100)*prepared['total_steps']/3600,
        technical_weights_discarded=True,confirmation_access=False,
        files={name:sha(HERE/name) for name in ['smoke.py','runtime.py','control.py','evaluation.py','r33_common.py']})
    save(output,result);state('SMOKE_PASSED_NOT_STARTED',active_process=False,pid=None)
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        state('SMOKE_ERROR',active_process=False,pid=None,error=repr(exc),traceback=traceback.format_exc());raise
