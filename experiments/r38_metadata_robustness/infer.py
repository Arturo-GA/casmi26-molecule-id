import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r38_common import *
import numpy as np,torch
import importlib.util
# Import only the already-audited model construction/correction helpers.
sys.path.insert(0,str(R37))
spec=importlib.util.spec_from_file_location('r37_frozen_infer',R37/'infer.py')
source=importlib.util.module_from_spec(spec);spec.loader.exec_module(source)
model,corrected,settings=source.model,source.corrected,source.settings
from foundation_model import make_blocks
os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')

class Observed:
    def __init__(self):
        self.a={name:np.load(R32/f'data/{name}.npy',mmap_mode='r') for name in ('spectra','offsets','conditions','adduct','instrument')}
    def batch(self,rows,device='cuda'):
        a=self.a;o=a['offsets'];spectra=[np.array(a['spectra'][o[i]:o[i+1]],copy=True) for i in rows]
        return make_blocks(spectra,a['conditions'][rows],a['adduct'][rows],a['instrument'][rows],device=device)

def transform(b,mode):
    result=dict(b)
    result['conditions']=b['conditions'].clone();result['instrument']=b['instrument'].clone()
    if mode in ('hide_ce','hide_both'):result['conditions'][:,1:5]=0
    if mode in ('hide_instrument','hide_both'):result['instrument'].zero_()
    return result

@torch.inference_mode()
def smoke():
    assert not (HERE/'checks/smoke.json').exists();start=time.monotonic();settings()
    data=Observed();pairs=np.load(R34/'inputs/development_pairs.npy');stats=read(R34/'inputs/target_statistics.json')
    ids=np.load(R34/'inputs/development_ids.npy');ix=np.array(sorted(range(len(ids)),key=lambda i:hashlib.sha256(('R38-smoke|'+str(int(ids[i]))).encode()).hexdigest())[:12])
    b=data.batch(pairs[ix].reshape(-1));reports={}
    for mode in MODES:
        changed=transform(b,mode)
        for key in b:
            if key not in ('conditions','instrument'):assert torch.equal(b[key],changed[key]),key
        assert torch.equal(b['conditions'][:,[0,5]],changed['conditions'][:,[0,5]])
        if mode in ('hide_ce','hide_both'):assert not changed['conditions'][:,1:5].any()
        if mode in ('hide_instrument','hide_both'):assert not changed['instrument'].any()
    for arm in ARMS:
        net=model(arm).cuda();out=corrected(net(b),stats).reshape(12,2,-1).mean(1).cpu().numpy()
        stored=np.load(logits_path(arm,'original'),mmap_mode='r')
        np.testing.assert_allclose(out,stored[ix],rtol=1e-4,atol=.002)
        benchmark=[]
        for mode in MODES[1:]:
            altered=transform(b,mode);torch.cuda.synchronize();t=time.monotonic()
            pred=corrected(net(altered),stats).cpu().numpy();torch.cuda.synchronize()
            benchmark.append(time.monotonic()-t);assert np.isfinite(pred).all()
        small=data.batch(pairs[ix[:1]].reshape(-1),'cpu');small=transform(small,'hide_both')
        expected=corrected(net({k:v.cuda() for k,v in small.items()}),stats).cpu().numpy()
        cpu=net.cpu();actual=corrected(cpu(small),stats).numpy()
        prob=float(abs(1/(1+np.exp(-np.clip(actual,-60,60)))-1/(1+np.exp(-np.clip(expected,-60,60)))).max())
        assert abs(actual-expected).max()<.01 and prob<.0005
        reports[arm]=dict(original_max_error=float(abs(out-stored[ix]).max()),cpu_gpu_masked_probability_error=prob,
            seconds_12_queries_3_masks=sum(benchmark),projected_seconds_4096_3_masks=sum(benchmark)*4096/12)
        del net,cpu
        torch.cuda.empty_cache()
    report=dict(status='PASS_R38_SMOKE',utc=utc(),seconds=time.monotonic()-start,arms=reports,
        indices=ix.tolist(),transform_contract_verified=True,cpu_threads=torch.get_num_threads(),
        peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,script_sha256=sha(__file__))
    save(HERE/'checks/smoke.json',report);log('SMOKE_PASS',**report)

@torch.inference_mode()
def run():
    assert not (HERE/'prediction_freeze.json').exists();start=time.monotonic();settings();data=Observed()
    pairs=np.load(R34/'inputs/development_pairs.npy');bounds=np.load(R34/'inputs/development_boundaries.npy')
    stats=read(R34/'inputs/target_statistics.json');files={};timings={}
    for arm in ARMS:
        net=model(arm).cuda();maps={};begin=time.monotonic()
        for mode in MODES[1:]:maps[mode]=np.lib.format.open_memmap(logits_path(arm,mode).with_suffix('.tmp'),mode='w+',dtype=np.float32,shape=(4096,4096))
        for bi,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):
            b=data.batch(pairs[lo:hi].reshape(-1))
            for mode in MODES[1:]:
                value=corrected(net(transform(b,mode)),stats).reshape(hi-lo,2,-1).mean(1).cpu().numpy()
                assert np.isfinite(value).all();maps[mode][lo:hi]=value
            if (bi+1)%64==0:
                state('INFERENCE',active_process=True,pid=os.getpid(),arm=arm,queries_done=int(hi),queries_total=4096)
                log('INFERENCE_PROGRESS',arm=arm,queries=int(hi),seconds=time.monotonic()-start)
        for mode in MODES[1:]:maps[mode].flush()
        maps.clear()
        for mode in MODES[1:]:
            path=logits_path(arm,mode);os.replace(path.with_suffix('.tmp'),path);files[path.name]=sha(path)
        timings[arm]=time.monotonic()-begin;log('ARM_COMPLETE',arm=arm,seconds=timings[arm])
        del net
        torch.cuda.empty_cache()
    report=dict(status='PREDICTIONS_FROZEN',utc=utc(),seconds=time.monotonic()-start,files=files,timings=timings,
        peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,query_answers_predictor_input=False,
        precursor_unchanged=True,all_peaks_unchanged=True,weights_updated=False,freeze_sha256=sha(HERE/'RUN_FREEZE.json'))
    save(HERE/'prediction_freeze.json',report);log('INFERENCE_FROZEN',seconds=report['seconds'])

if __name__=='__main__':
    if '--smoke' in sys.argv:smoke()
    else:run()
