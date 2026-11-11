import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from learning import *

def main():
    assert not (HERE/'checks/smoke.json').exists();start=time.perf_counter();torch_settings(torch)
    nets,opts,schedulers=build();initial={a:digest(n) for a,n in nets.items()};data=Inputs();contract=Targets()
    pairs=np.load(HERE/'inputs/train_0_pairs.npy');neg=np.load(HERE/'inputs/train_0_negatives.npy');ids=np.load(HERE/'inputs/train_0_ids.npy');bounds=np.load(HERE/'inputs/train_0_bounds.npy')
    lo,hi=bounds[:2];b=data.batch(pairs[lo:hi].reshape(-1));t=contract.get(ids[lo:hi],neg[lo:hi],require_fit=True)
    codes=np.arange(hi-lo)%4;c=masked(b,codes)
    assert torch.equal(b['conditions'][:,[0,5]],c['conditions'][:,[0,5]])
    for k in b:
        if k not in ('conditions','instrument'):assert torch.equal(b[k],c[k]),k
    for i,code in enumerate(codes):
        for row in (2*i,2*i+1):
            assert torch.equal(c['conditions'][row,1:5],torch.zeros_like(b['conditions'][row,1:5]) if code in (1,3) else b['conditions'][row,1:5])
            assert int(c['instrument'][row])==(0 if code in (2,3) else int(b['instrument'][row]))
    update(nets,opts,schedulers,b,t,contract,np.zeros(hi-lo,dtype=int),0)
    assert digest(nets[ARMS[0]])==digest(nets[ARMS[1]]),'Identical branches must have identical update'
    del nets,opts,schedulers
    nets,opts,schedulers=build();assert all(digest(nets[a])==initial[a] for a in ARMS)
    records=[];elapsed=[]
    for step in range(24):
        torch.cuda.synchronize();begin=time.perf_counter()
        records.append(update(nets,opts,schedulers,b,t,contract,codes,step));torch.cuda.synchronize();elapsed.append(time.perf_counter()-begin)
    assert all(records[-1][a]['loss']<records[0][a]['loss'] for a in ARMS),'Technical fit objective must decrease'
    tmp=HERE/'checks/technical_resume.pt';write_checkpoint(tmp,checkpoint(nets,opts,schedulers,dict(step=24)))
    update(nets,opts,schedulers,b,t,contract,codes,24);expected={a:digest(n) for a,n in nets.items()}
    restore(tmp,nets,opts,schedulers);update(nets,opts,schedulers,b,t,contract,codes,24)
    assert all(digest(nets[a])==expected[a] for a in ARMS),'Exact checkpoint continuation failed'
    # Benchmark several real batches and exercise the longest allowed fit pair.
    times=[]
    for step,index in enumerate(np.linspace(0,len(bounds)-2,16,dtype=int)):
        lo,hi=bounds[index:index+2];b=data.batch(pairs[lo:hi].reshape(-1));t=contract.get(ids[lo:hi],neg[lo:hi],require_fit=True)
        torch.cuda.synchronize();begin=time.perf_counter();update(nets,opts,schedulers,b,t,contract,np.arange(hi-lo)%4,100+step)
        torch.cuda.synchronize();times.append(time.perf_counter()-begin)
    lengths=np.diff(data.a['offsets']);worst=int(np.argmax(lengths[pairs].sum(1)));b=data.batch(pairs[worst:worst+1].reshape(-1))
    t=contract.get(ids[worst:worst+1],neg[worst:worst+1],require_fit=True);update(nets,opts,schedulers,b,t,contract,np.array([3]),200)
    total=read(HERE/'prepared.json')['total_steps']
    result=dict(status='PASS_TECHNICAL_ONLY',utc=utc(),seconds=time.perf_counter()-start,initial_model_digests=initial,
        exact_clean_branch_update=True,exact_resume=True,transform_contract=True,technical_weights_discarded=True,
        initial_loss={a:records[0][a]['loss'] for a in ARMS},final_repeated_fit_loss={a:records[-1][a]['loss'] for a in ARMS},
        paired_step_seconds=float(np.mean(times)),projected_training_minutes=float(np.mean(times)*total/60),
        worst_pair_peaks=int(lengths[pairs[worst]].sum()),peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,
        threads=torch.get_num_threads(),learning_script_sha256=sha(HERE/'learning.py'),smoke_script_sha256=sha(__file__))
    save(HERE/'checks/smoke.json',result);log('SMOKE_PASS',**result)

if __name__=='__main__':main()
